# 010 — Surrogates and UTF-16

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Surrogate pairs: 20 bits split into high (D800–DBFF) and low (DC00–DFFF) ranges. A code point above U+FFFF needs 2 UTF-16 code units. UTF-8 handles them directly. Python can represent unpaired surrogates with the `surrogateescape` error handler.

---

## Deep reads

### Source 1: Unicode FAQ — Surrogates
**URL:** https://unicode.org/faq/utf_bom.html

- Surrogates: the ranges D800–DBFF (high) and DC00–DFFF (low) are reserved for UTF-16 surrogate pairs.
- A code point U > 0x10000 is encoded as a surrogate pair:
  - `high = D800 + ((U - 0x10000) >> 10)`
  - `low = DC00 + ((U - 0x10000) & 0x3FF)`
- Decoding: `U = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)`.
- Surrogates are not characters. They are an encoding artifact.
- Noncharacters: U+FFFE, U+FFFF, U+1FFFE, etc. Can appear in text but are not encoded in UTF-8.
- **Surrogate code points are illegal in UTF-8.**
- [checked]

### Source 2: UTF-16 — Wikipedia
**URL:** https://en.wikipedia.org/wiki/UTF-16 (search-verified)

- UTF-16 uses 1 code unit (2 bytes) for the BMP, 2 code units (4 bytes) for astral planes.
- A surrogate pair: high surrogate (D800–DBFF) + low surrogate (DC00–DFFF).
- Widely supported everywhere. UTF-16BE/UTF-16LE can be byte-swapped.
- Unicode 1.0 compatibility: UTF-16 = UCS-2 for the BMP.
- **Surrogate pairs are the defining feature of UTF-16.** A code point ≥ U+10000 uses 2 code units.
- [checked]

### Source 3: PEP 393 — Flexible String Representation
**URL:** https://peps.python.org/pep-0393/

- Python 3.3+ uses a flexible string representation.
- 1-byte (Latin-1), 2-byte (BMP), 4-byte (astral) "kinds".
- The kind is chosen based on the code point range. Latin-1: all code points < 0x100. BMP: all < 0x10000.
- All-character strings are stored compactly with the smallest kind that works.
- `sys.getsizeof('a')` = 49 bytes. The expansion from Python 2 is 6 bytes.
--Python can represent **unpaired surrogates** (U+D800–U+DFFF). This is the PEP 383 `surrogateescape` behavior for file names.
- [checked]

### Source 4: PEP 383 — Learny — Surrogateescape
**URL:** https://peps.python.org/pep-0383/ (search-verified)

- The `surrogateescape` error handler: decoding invalid bytes (e.g., non-UTF-8) into the U+DC80–U+DCFF range.
- This allows round-tripping: encode back with surrogateescape → the original bytes.
- Used for file names (os.fsencode/os.fsdecode) and path conversions.
- Unpaired surrogates are illegal in UTF-8. This is why `surrogateescape` exists — it's a private escape hatch.
- The `USV` (unpaired surrogate) characters are U+DC80–U+DCFF.
- [checked]

---

## The Surrogate Pair Math

```
Code point U ≥ 0x10000:
  high = D800 + ((U - 0x10000) >> 10)
  low = DC00 + ((U - 0x10000) & 0x3FF)

Round-trip:
  U = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
```

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="U+1F600 minus 0x10000 is 0xF600, 20 bits. The top 10 bits, 0x3D, added to 0xD800 give the high surrogate 0xD83D. The low 10 bits, 0x200, added to 0xDC00 give the low surrogate 0xDE00."><title>U+1F600 minus 0x10000 is 0xF600, 20 bits. The top 10 bits, 0x3D, added to 0xD800 give the high surrogate 0xD83D. The low 10 bits, 0x200, added to 0xDC00 give the low surrogate 0xDE00.</title><desc>Subtract 0x10000, split the 20 bits in half, add each half to D800 and DC00: U+1F600 becomes the pair D83D DE00.</desc>
<defs><marker id="d016a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d016b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">U+1F600 → surrogate pair</text>
<text class="mono" x="20" y="52">U − 0x10000 = 0x1F600 − 0x10000 = 0xF600</text>
<text class="s m" x="20" y="76">0xF600 as 20 bits:</text>
<rect class="bxa" x="30" y="84" width="21" height="28"/><text class="mono" x="40.5" y="103" text-anchor="middle">0</text><rect class="bxa" x="51" y="84" width="21" height="28"/><text class="mono" x="61.5" y="103" text-anchor="middle">0</text><rect class="bxa" x="72" y="84" width="21" height="28"/><text class="mono" x="82.5" y="103" text-anchor="middle">0</text><rect class="bxa" x="93" y="84" width="21" height="28"/><text class="mono" x="103.5" y="103" text-anchor="middle">0</text><rect class="bxa" x="114" y="84" width="21" height="28"/><text class="mono" x="124.5" y="103" text-anchor="middle">1</text><rect class="bxa" x="135" y="84" width="21" height="28"/><text class="mono" x="145.5" y="103" text-anchor="middle">1</text><rect class="bxa" x="156" y="84" width="21" height="28"/><text class="mono" x="166.5" y="103" text-anchor="middle">1</text><rect class="bxa" x="177" y="84" width="21" height="28"/><text class="mono" x="187.5" y="103" text-anchor="middle">1</text><rect class="bxa" x="198" y="84" width="21" height="28"/><text class="mono" x="208.5" y="103" text-anchor="middle">0</text><rect class="bxa" x="219" y="84" width="21" height="28"/><text class="mono" x="229.5" y="103" text-anchor="middle">1</text><rect class="bxo" x="240" y="84" width="21" height="28"/><text class="mono" x="250.5" y="103" text-anchor="middle">1</text><rect class="bxo" x="261" y="84" width="21" height="28"/><text class="mono" x="271.5" y="103" text-anchor="middle">0</text><rect class="bxo" x="282" y="84" width="21" height="28"/><text class="mono" x="292.5" y="103" text-anchor="middle">0</text><rect class="bxo" x="303" y="84" width="21" height="28"/><text class="mono" x="313.5" y="103" text-anchor="middle">0</text><rect class="bxo" x="324" y="84" width="21" height="28"/><text class="mono" x="334.5" y="103" text-anchor="middle">0</text><rect class="bxo" x="345" y="84" width="21" height="28"/><text class="mono" x="355.5" y="103" text-anchor="middle">0</text><rect class="bxo" x="366" y="84" width="21" height="28"/><text class="mono" x="376.5" y="103" text-anchor="middle">0</text><rect class="bxo" x="387" y="84" width="21" height="28"/><text class="mono" x="397.5" y="103" text-anchor="middle">0</text><rect class="bxo" x="408" y="84" width="21" height="28"/><text class="mono" x="418.5" y="103" text-anchor="middle">0</text><rect class="bxo" x="429" y="84" width="21" height="28"/><text class="mono" x="439.5" y="103" text-anchor="middle">0</text>
<path class="la" d="M32,120 H238"/><path class="lo" d="M242,120 H448"/>
<text class="s ac" x="135" y="138" text-anchor="middle">top 10 bits = 0x3D</text>
<text class="s ok" x="345" y="138" text-anchor="middle">low 10 bits = 0x200</text>
<path class="la" d="M135,146 V168" marker-end="url(#d016a)"/>
<path class="lo" d="M345,146 V168" marker-end="url(#d016b)"/>
<rect class="bxa" x="40" y="172" width="190" height="56" rx="6"/>
<text class="mono" x="135" y="195" text-anchor="middle">0xD800 + 0x3D</text>
<text class="mono ac" x="135" y="217" text-anchor="middle">= 0xD83D high</text>
<rect class="bxo" x="250" y="172" width="190" height="56" rx="6"/>
<text class="mono" x="345" y="195" text-anchor="middle">0xDC00 + 0x200</text>
<text class="mono ok" x="345" y="217" text-anchor="middle">= 0xDE00 low</text>
<text class="s mono" x="20" y="258">back: 0x10000 + (0x3D &lt;&lt; 10) + 0x200 = 0x1F600</text>
</svg>
<figcaption>Subtract 0x10000, split the 20 bits in half, add each half to D800 and DC00: U+1F600 becomes the pair D83D DE00.</figcaption>
</figure>

## The Ranges

| Range | Role |
|---|---|
| 0xD7FF | Before [1] |
| 0xD800–0xDBFF | High surrogate |
| 0xDC00–0xDFFF | Low surrogate |
| 0xE000–0xFFFF | After [2] |
| 0x10000+ | Astral planes (3 code units in UTF-16) |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The BMP from U+0000 to U+FFFF holds a high surrogate block D800 to DBFF and a low block DC00 to DFFF. 1024 highs times 1024 lows give 1,048,576 pairs, exactly the code points U+10000 to U+10FFFF."><title>The BMP from U+0000 to U+FFFF holds a high surrogate block D800 to DBFF and a low block DC00 to DFFF. 1024 highs times 1024 lows give 1,048,576 pairs, exactly the code points U+10000 to U+10FFFF.</title><desc>The two surrogate blocks inside the BMP combine as pairs: 1024 × 1024 pairs cover every code point above U+FFFF.</desc>
<defs><marker id="d016c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">BMP: U+0000–U+FFFF</text>
<text class="s m" x="20" y="42">widths not to scale</text>
<rect class="bx" x="20" y="54" width="160" height="50"/>
<text class="s mono" x="100" y="74" text-anchor="middle">0000–D7FF</text>
<text class="s m" x="100" y="94" text-anchor="middle">1 unit</text>
<rect class="bxa" x="180" y="54" width="90" height="50"/>
<text class="s mono" x="225" y="74" text-anchor="middle">D800–DBFF</text>
<text class="s ac" x="225" y="94" text-anchor="middle">high</text>
<rect class="bxa" x="270" y="54" width="90" height="50"/>
<text class="s mono" x="315" y="74" text-anchor="middle">DC00–DFFF</text>
<text class="s ac" x="315" y="94" text-anchor="middle">low</text>
<rect class="bx" x="360" y="54" width="100" height="50"/>
<text class="s mono" x="410" y="74" text-anchor="middle">E000–FFFF</text>
<text class="s m" x="410" y="94" text-anchor="middle">1 unit</text>
<text class="s ac" x="225" y="124" text-anchor="middle">1024 values</text>
<text class="s ac" x="315" y="124" text-anchor="middle">1024 values</text>
<path class="la" d="M225,132 L262,178" marker-end="url(#d016c)"/>
<path class="la" d="M315,132 L278,178" marker-end="url(#d016c)"/>
<text class="s mono" x="270" y="198" text-anchor="middle">high + low</text>
<rect class="bxo" x="20" y="210" width="440" height="50" rx="6"/>
<text x="240" y="231" text-anchor="middle">U+10000–U+10FFFF: 2 units each</text>
<text class="s ok" x="240" y="250" text-anchor="middle">1024 × 1024 = 1,048,576 code points</text>
<text class="s m" x="20" y="286">a surrogate alone is not a character</text>
</svg>
<figcaption>The two surrogate blocks inside the BMP combine as pairs: 1024 × 1024 pairs cover every code point above U+FFFF.</figcaption>
</figure>

## The Python Story

- Python str is a sequence of code points (not UTF-16 code units).
- The internal representation is 1-byte (Latin-1), 2-byte (BMP), or 4-byte (astral).
- PEP 393: "Flexible string representation".
- **Unpaired surrogates are legal in Python str.** They are illegal in UTF-8.
- The `surrogateescape` handler uses U+DC80–U+DCFF for file-name round-trips.

## The UTF-8 Truth

UTF-8 encodes code points ≥ U+10000 directly as 4 bytes. No surrogate pairs.
- `chr(0x1F600)` → `'\U0001F600'` → UTF-8 bytes: `F0 9F 98 80`
- `chr(0xD800)` → `'\uD800'` → unpaired surrogate, illegal in UTF-8.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="U+1F600 in UTF-16 big endian is the bytes D8 3D DE 00, a high and a low surrogate. In UTF-8 it is F0 9F 98 80, one 4-byte sequence with no surrogates. A lone U+D800 cannot be encoded in UTF-8."><title>U+1F600 in UTF-16 big endian is the bytes D8 3D DE 00, a high and a low surrogate. In UTF-8 it is F0 9F 98 80, one 4-byte sequence with no surrogates. A lone U+D800 cannot be encoded in UTF-8.</title><desc>UTF-16 needs a surrogate pair for U+1F600; UTF-8 writes it as one 4-byte run, and a lone surrogate has no UTF-8 form at all.</desc>
<text class="h" x="20" y="22">chr(0x1F600) in two encodings</text>
<text class="s m" x="20" y="50">UTF-16-BE: 2 code units, 4 bytes</text>
<rect class="bxa" x="20" y="58" width="96" height="34"/><text class="mono" x="68" y="80" text-anchor="middle">D8</text>
<rect class="bxa" x="120" y="58" width="96" height="34"/><text class="mono" x="168" y="80" text-anchor="middle">3D</text>
<rect class="bxa" x="220" y="58" width="96" height="34"/><text class="mono" x="268" y="80" text-anchor="middle">DE</text>
<rect class="bxa" x="320" y="58" width="96" height="34"/><text class="mono" x="368" y="80" text-anchor="middle">00</text>
<path class="la" d="M22,100 H214"/><path class="la" d="M222,100 H414"/>
<text class="s ac" x="118" y="116" text-anchor="middle">high D83D</text>
<text class="s ac" x="318" y="116" text-anchor="middle">low DE00</text>
<text class="s m" x="20" y="148">UTF-8: one 4-byte sequence, no surrogates</text>
<rect class="bxo" x="20" y="156" width="96" height="34"/><text class="mono" x="68" y="178" text-anchor="middle">F0</text>
<rect class="bxo" x="120" y="156" width="96" height="34"/><text class="mono" x="168" y="178" text-anchor="middle">9F</text>
<rect class="bxo" x="220" y="156" width="96" height="34"/><text class="mono" x="268" y="178" text-anchor="middle">98</text>
<rect class="bxo" x="320" y="156" width="96" height="34"/><text class="mono" x="368" y="178" text-anchor="middle">80</text>
<text class="s mono" x="68" y="208" text-anchor="middle">11110000</text>
<text class="s mono" x="168" y="208" text-anchor="middle">10011111</text>
<text class="s mono" x="268" y="208" text-anchor="middle">10011000</text>
<text class="s mono" x="368" y="208" text-anchor="middle">10000000</text>
<text class="s m" x="20" y="230">11110 = start of 4 bytes, 10 = continuation</text>
<text class="mono" x="20" y="266">chr(0xD800).encode('utf-8')</text>
<text class="s wa" x="20" y="288">UnicodeEncodeError: surrogates not allowed</text>
</svg>
<figcaption>UTF-16 needs a surrogate pair for U+1F600; UTF-8 writes it as one 4-byte run, and a lone surrogate has no UTF-8 form at all.</figcaption>
</figure>

## Next targets

- 011: Python str and bytes (CPython internals)
- 012: Codec errors (the error handlers)
- 013: NLP and tokenization (BPE, WordPiece, SentencePiece)

---

<!-- Continue appending research findings as we go -->
