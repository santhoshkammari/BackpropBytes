# 006 — ASCII and Unicode

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

ASCII: 128 characters (0-127), the American standard for information interchange. Unicode: 1,112,064 code points (U+0000–U+10FFFF), the universal character set. UTF-8 is the encoding that maps one to the other. The history: ASCII → Unicode → UTF-8.

---

## Deep reads

### Source 1: ASCII — Wikipedia
**URL:** https://en.wikipedia.org/wiki/ASCII (search-verified)

- ASCII is a character encoding of text. It uses 7 bits to represent 128 characters (0–127).
- 0–31: control characters. 32: space. 33–126: printable characters. 127: delete.
- ASCII is limited to basic Latin letters, digits, and symbols. It can represent ~1500 locales.
- ASCII cannot represent accented characters, emoji, or non-Latin scripts.
- [checked]

### Source 2: Unicode — Wikipedia
**URL:** https://en.wikipedia.org/wiki/Unicode (search-verified)

- Unicode is a character encoding standard. It covers 1,112,064 valid code points.
- Code points range from U+0000 to U+10FFFF.
- The Unicode Standard defines characters for all modern scripts and historic scripts.
- UTF-8 is the most common encoding. UTF-16/UTF-32 exist for fixed-width needs.
- The Unicode Consortium maintains the standard.
- [checked]

### Source 3: The History of Unicode
**URL:** https://docs.python.org/3/howto/unicode.html (search-verified)

- Python 2 used `str` = 8-bit, `unicode` = 16/32-bit. Python 3 uses `str` = Unicode code points.
- The `chr()`/`ord()` pair: `ord('é')` → U+00E9, `chr(0x6D)` → 'm'.
- Python 3 source is UTF-8 by default.
- The `codecs` module handles encoding/decoding.
- [checked]

### Source 4: Fluent Python — Code Points
**URL:** https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/ch04.html

- A code point is a number. A character is an abstract entity.
- `chr(0x6D)` → 'm', `ord('m')` → 109.
- The internal representation is an implementation detail. It never leaks into files.
- Unicode has near-universal coverage but is not complete — 1.3 million code points remain unassigned.
- [checked]

---

## The Table

| Layer | What | Scope |
|---|---|---|
| ASCII | 7-bit, 128 chars | Basic Latin |
| Unicode | 21-bit, 1,112,064 code points | Universal |
| UTF-8 | Variable-width, 1-4 bytes | Encoding of Unicode |
| UTF-16 | Fixed-width, 2 or 4 bytes | Encoding of Unicode |
| UTF-32 | Fixed-width, 4 bytes | Encoding of Unicode |

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Bytes for m, é and U+1F600 in UTF-8, UTF-16 and UTF-32 (big-endian, no BOM). UTF-8 uses 1, 2 and 4 bytes. UTF-16 uses 2, 2 and 4 bytes as a surrogate pair. UTF-32 always uses 4 bytes."><title>Bytes for m, é and U+1F600 in UTF-8, UTF-16 and UTF-32 (big-endian, no BOM). UTF-8 uses 1, 2 and 4 bytes. UTF-16 uses 2, 2 and 4 bytes as a surrogate pair. UTF-32 always uses 4 bytes.</title><desc>Same three characters in the three encodings (big-endian, no BOM): only UTF-32 has a fixed width; UTF-16 needs a 4-byte surrogate pair above U+FFFF.</desc>
<text class="h" x="154" y="30" text-anchor="middle">UTF-8</text><text class="h" x="266" y="30" text-anchor="middle">UTF-16</text><text class="h" x="378" y="30" text-anchor="middle">UTF-32</text><text x="20" y="58">'m'</text><text class="s m" x="20" y="76">U+006D</text><rect class="bxa" x="104" y="44" width="25" height="26"/><text class="s" x="116.5" y="62" text-anchor="middle">6D</text><text class="s m" x="154" y="86" text-anchor="middle">1 byte</text><rect class="bx" x="216" y="44" width="25" height="26"/><text class="s" x="228.5" y="62" text-anchor="middle">00</text><rect class="bx" x="241" y="44" width="25" height="26"/><text class="s" x="253.5" y="62" text-anchor="middle">6D</text><text class="s m" x="266" y="86" text-anchor="middle">2 bytes</text><rect class="bx" x="328" y="44" width="25" height="26"/><text class="s" x="340.5" y="62" text-anchor="middle">00</text><rect class="bx" x="353" y="44" width="25" height="26"/><text class="s" x="365.5" y="62" text-anchor="middle">00</text><rect class="bx" x="378" y="44" width="25" height="26"/><text class="s" x="390.5" y="62" text-anchor="middle">00</text><rect class="bx" x="403" y="44" width="25" height="26"/><text class="s" x="415.5" y="62" text-anchor="middle">6D</text><text class="s m" x="378" y="86" text-anchor="middle">4 bytes</text><text x="20" y="116">'é'</text><text class="s m" x="20" y="134">U+00E9</text><rect class="bxa" x="104" y="102" width="25" height="26"/><text class="s" x="116.5" y="120" text-anchor="middle">C3</text><rect class="bxa" x="129" y="102" width="25" height="26"/><text class="s" x="141.5" y="120" text-anchor="middle">A9</text><text class="s m" x="154" y="144" text-anchor="middle">2 bytes</text><rect class="bx" x="216" y="102" width="25" height="26"/><text class="s" x="228.5" y="120" text-anchor="middle">00</text><rect class="bx" x="241" y="102" width="25" height="26"/><text class="s" x="253.5" y="120" text-anchor="middle">E9</text><text class="s m" x="266" y="144" text-anchor="middle">2 bytes</text><rect class="bx" x="328" y="102" width="25" height="26"/><text class="s" x="340.5" y="120" text-anchor="middle">00</text><rect class="bx" x="353" y="102" width="25" height="26"/><text class="s" x="365.5" y="120" text-anchor="middle">00</text><rect class="bx" x="378" y="102" width="25" height="26"/><text class="s" x="390.5" y="120" text-anchor="middle">00</text><rect class="bx" x="403" y="102" width="25" height="26"/><text class="s" x="415.5" y="120" text-anchor="middle">E9</text><text class="s m" x="378" y="144" text-anchor="middle">4 bytes</text><text x="20" y="174">emoji</text><text class="s m" x="20" y="192">U+1F600</text><rect class="bxa" x="104" y="160" width="25" height="26"/><text class="s" x="116.5" y="178" text-anchor="middle">F0</text><rect class="bxa" x="129" y="160" width="25" height="26"/><text class="s" x="141.5" y="178" text-anchor="middle">9F</text><rect class="bxa" x="154" y="160" width="25" height="26"/><text class="s" x="166.5" y="178" text-anchor="middle">98</text><rect class="bxa" x="179" y="160" width="25" height="26"/><text class="s" x="191.5" y="178" text-anchor="middle">80</text><text class="s m" x="154" y="202" text-anchor="middle">4 bytes</text><rect class="bxw" x="216" y="160" width="25" height="26"/><text class="s" x="228.5" y="178" text-anchor="middle">D8</text><rect class="bxw" x="241" y="160" width="25" height="26"/><text class="s" x="253.5" y="178" text-anchor="middle">3D</text><rect class="bxw" x="266" y="160" width="25" height="26"/><text class="s" x="278.5" y="178" text-anchor="middle">DE</text><rect class="bxw" x="291" y="160" width="25" height="26"/><text class="s" x="303.5" y="178" text-anchor="middle">00</text><text class="s wa" x="266" y="202" text-anchor="middle">4: pair</text><rect class="bx" x="328" y="160" width="25" height="26"/><text class="s" x="340.5" y="178" text-anchor="middle">00</text><rect class="bx" x="353" y="160" width="25" height="26"/><text class="s" x="365.5" y="178" text-anchor="middle">01</text><rect class="bx" x="378" y="160" width="25" height="26"/><text class="s" x="390.5" y="178" text-anchor="middle">F6</text><rect class="bx" x="403" y="160" width="25" height="26"/><text class="s" x="415.5" y="178" text-anchor="middle">00</text><text class="s m" x="378" y="202" text-anchor="middle">4 bytes</text>
<text class="s" x="20" y="226">UTF-8: 1–4 bytes · UTF-16: 2 or 4 · UTF-32: always 4</text>
</svg>
<figcaption>Same three characters in the three encodings (big-endian, no BOM): only UTF-32 has a fixed width; UTF-16 needs a 4-byte surrogate pair above U+FFFF.</figcaption>
</figure>

## The History

1. ASCII (1963): 7-bit, 128 characters. Limited to Latin.
2. Latin-1 (1980s): 8-bit, 256 characters. Added accented letters.
3. Unicode (1991): 16-bit, 65,536 code points. Universal.
4. UTF-8 (1992): Variable-width, 1-4 bytes. ASCII-compatible.
5. Python 3 (2010): `str` = Unicode code points. UTF-8 default.

## The Code Point Math

- ASCII: 0–127 (128 chars)
- Unicode: 0–1,112,064 (1.1M code points)
- 17 planes × 65,536 = 1,114,112. Surrogates remove 2,048. Emoji in planes 1-16.
- `chr(0x1F600)` → 😀 (the grinning face emoji)
- `ord('😀')` → 127,744

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Unicode has 17 planes of 65,536 code points. Plane 0 holds ASCII, Latin-1 and the 2,048 surrogates. 17 times 65,536 minus 2,048 gives 1,112,064 valid code points. U+1F600 is in plane 1."><title>Unicode has 17 planes of 65,536 code points. Plane 0 holds ASCII, Latin-1 and the 2,048 surrogates. 17 times 65,536 minus 2,048 gives 1,112,064 valid code points. U+1F600 is in plane 1.</title><desc>The code space is 17 planes; take away the 2,048 surrogates in plane 0 and 1,112,064 valid code points remain.</desc>
<text class="h" x="20" y="24">Unicode: 17 planes of 65,536</text>
<rect class="bxa" x="20" y="40" width="26" height="34"/><text class="s" x="33" y="62" text-anchor="middle">0</text><rect class="bx" x="46" y="40" width="26" height="34"/><text class="s" x="59" y="62" text-anchor="middle">1</text><rect class="bx" x="72" y="40" width="26" height="34"/><text class="s" x="85" y="62" text-anchor="middle">2</text><rect class="bx" x="98" y="40" width="26" height="34"/><text class="s" x="111" y="62" text-anchor="middle">3</text><rect class="bx" x="124" y="40" width="26" height="34"/><text class="s" x="137" y="62" text-anchor="middle">4</text><rect class="bx" x="150" y="40" width="26" height="34"/><text class="s" x="163" y="62" text-anchor="middle">5</text><rect class="bx" x="176" y="40" width="26" height="34"/><text class="s" x="189" y="62" text-anchor="middle">6</text><rect class="bx" x="202" y="40" width="26" height="34"/><text class="s" x="215" y="62" text-anchor="middle">7</text><rect class="bx" x="228" y="40" width="26" height="34"/><text class="s" x="241" y="62" text-anchor="middle">8</text><rect class="bx" x="254" y="40" width="26" height="34"/><text class="s" x="267" y="62" text-anchor="middle">9</text><rect class="bx" x="280" y="40" width="26" height="34"/><text class="s" x="293" y="62" text-anchor="middle">10</text><rect class="bx" x="306" y="40" width="26" height="34"/><text class="s" x="319" y="62" text-anchor="middle">11</text><rect class="bx" x="332" y="40" width="26" height="34"/><text class="s" x="345" y="62" text-anchor="middle">12</text><rect class="bx" x="358" y="40" width="26" height="34"/><text class="s" x="371" y="62" text-anchor="middle">13</text><rect class="bx" x="384" y="40" width="26" height="34"/><text class="s" x="397" y="62" text-anchor="middle">14</text><rect class="bx" x="410" y="40" width="26" height="34"/><text class="s" x="423" y="62" text-anchor="middle">15</text><rect class="bx" x="436" y="40" width="26" height="34"/><text class="s" x="449" y="62" text-anchor="middle">16</text>
<path class="la" d="M20,82 H46"/><path class="ln" d="M48,82 H462"/>
<text class="s ac" x="20" y="100">BMP U+0000–FFFF</text>
<text class="s m" x="270" y="100" text-anchor="middle">planes 1–16: U+10000–10FFFF</text>
<text class="s m" x="20" y="126">Inside plane 0 (not to scale)</text>
<rect class="bxo" x="20" y="134" width="64" height="34"/><text class="s" x="52" y="156" text-anchor="middle">ASCII</text>
<rect class="bx" x="84" y="134" width="70" height="34"/><text class="s" x="119" y="156" text-anchor="middle">Latin-1</text>
<rect class="bx" x="154" y="134" width="136" height="34"/><text class="s" x="222" y="156" text-anchor="middle">…</text>
<rect class="bxw" x="290" y="134" width="90" height="34"/><text class="s" x="335" y="156" text-anchor="middle">surrogate</text>
<rect class="bx" x="380" y="134" width="80" height="34"/><text class="s" x="420" y="156" text-anchor="middle">…</text>
<text class="s m" x="52" y="186" text-anchor="middle">0–7F</text>
<text class="s m" x="119" y="186" text-anchor="middle">80–FF</text>
<text class="s m" x="222" y="186" text-anchor="middle">100–D7FF</text>
<text class="s wa" x="335" y="186" text-anchor="middle">D800–DFFF</text>
<text class="s m" x="420" y="186" text-anchor="middle">E000–FFFF</text>
<rect class="bx" x="20" y="206" width="290" height="80" rx="6"/>
<text x="30" y="230">17 × 65,536 = 1,114,112</text>
<text class="wa" x="30" y="252">−  2,048 surrogates</text>
<text class="ok" x="30" y="274">=  1,112,064 valid</text>
<rect class="bxa" x="330" y="206" width="130" height="80" rx="6"/>
<text x="395" y="230" text-anchor="middle">U+1F600</text>
<text x="395" y="252" text-anchor="middle">= 128,512</text>
<text class="s m" x="395" y="274" text-anchor="middle">in plane 1</text>
</svg>
<figcaption>The code space is 17 planes; take away the 2,048 surrogates in plane 0 and 1,112,064 valid code points remain.</figcaption>
</figure>

## Next targets

- 007: Encoding and Decoding (the codecs module)
- 008: UTF-8 bit-level representation (the prefix structure)
- 009: BOM and byte-order marks (the endianness problem)

---

<!-- Continue appending research findings as we go -->
