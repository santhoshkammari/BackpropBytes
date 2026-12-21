# 009 — BOM and Byte-Order Marks

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The BOM (byte order mark) is U+FEFF. It appears at the start of a byte sequence. UTF-8 uses it as a signature (EF BB BF). UTF-16 uses it for endianness (FE FF = big-endian, FF FE = little-endian).

<figure class="dg">
<svg viewBox="0 0 480 274" role="img" aria-label="U+FEFF encoded five ways: UTF-8 EF BB BF; UTF-16 BE FE FF; UTF-16 LE FF FE; UTF-32 BE 00 00 FE FF; UTF-32 LE FF FE 00 00."><title>U+FEFF encoded five ways: UTF-8 EF BB BF; UTF-16 BE FE FF; UTF-16 LE FF FE; UTF-32 BE 00 00 FE FF; UTF-32 LE FF FE 00 00.</title><desc>The BOM is always U+FEFF; only its bytes change, and the order of FE and FF tells the reader the byte order.</desc>
<text class="h" x="20" y="24">One character, U+FEFF, five byte forms</text>
<text x="20" y="61">UTF-8</text><rect class="bxo" x="140" y="40" width="44" height="30"/><text class="mono" x="162" y="60" text-anchor="middle">EF</text><rect class="bxo" x="184" y="40" width="44" height="30"/><text class="mono" x="206" y="60" text-anchor="middle">BB</text><rect class="bxo" x="228" y="40" width="44" height="30"/><text class="mono" x="250" y="60" text-anchor="middle">BF</text><text class="s m" x="330" y="60">signature only</text><text x="20" y="103">UTF-16 BE</text><rect class="bxa" x="140" y="82" width="44" height="30"/><text class="mono" x="162" y="102" text-anchor="middle">FE</text><rect class="bxa" x="184" y="82" width="44" height="30"/><text class="mono" x="206" y="102" text-anchor="middle">FF</text><text class="s m" x="330" y="102">high byte first</text><text x="20" y="145">UTF-16 LE</text><rect class="bxa" x="140" y="124" width="44" height="30"/><text class="mono" x="162" y="144" text-anchor="middle">FF</text><rect class="bxa" x="184" y="124" width="44" height="30"/><text class="mono" x="206" y="144" text-anchor="middle">FE</text><text class="s m" x="330" y="144">low byte first</text><text x="20" y="187">UTF-32 BE</text><rect class="bx" x="140" y="166" width="44" height="30"/><text class="mono" x="162" y="186" text-anchor="middle">00</text><rect class="bx" x="184" y="166" width="44" height="30"/><text class="mono" x="206" y="186" text-anchor="middle">00</text><rect class="bxa" x="228" y="166" width="44" height="30"/><text class="mono" x="250" y="186" text-anchor="middle">FE</text><rect class="bxa" x="272" y="166" width="44" height="30"/><text class="mono" x="294" y="186" text-anchor="middle">FF</text><text class="s m" x="330" y="186">high byte first</text><text x="20" y="229">UTF-32 LE</text><rect class="bxa" x="140" y="208" width="44" height="30"/><text class="mono" x="162" y="228" text-anchor="middle">FF</text><rect class="bxa" x="184" y="208" width="44" height="30"/><text class="mono" x="206" y="228" text-anchor="middle">FE</text><rect class="bx" x="228" y="208" width="44" height="30"/><text class="mono" x="250" y="228" text-anchor="middle">00</text><rect class="bx" x="272" y="208" width="44" height="30"/><text class="mono" x="294" y="228" text-anchor="middle">00</text><text class="s m" x="330" y="228">low byte first</text>
<text class="s" x="20" y="266">Big-endian puts FE first; little-endian puts FF first.</text>
</svg>
<figcaption>The BOM is always U+FEFF; only its bytes change, and the order of FE and FF tells the reader the byte order.</figcaption>
</figure>

---

## Deep reads

### Source 1: Unicode FAQ — BOM
**URL:** https://unicode.org/faq/utf_bom.html

- U+FEFF is the byte order mark (BOM).
- Its name "BOM" is misleading: it's a "byte order mark" (EOF/BOM marker), not a byte-order hint for UTF-8.
- **UTF-8:** U+FEFF appears as `EF BB BF` at the beginning of a byte sequence. It's a signature, not an endianness hint.
- **UTF-16:** FE FF = big-endian, FF FE = little-endian.
- **UTF-32:** FF FE 00 00 = big-endian, 00 00 FE FF = little-endian.
- A BOM in a UTF-16/UTF-32 stream indicates the byte order.
- A BOM in a UTF-8 stream is a signature. It has no byte order.
- Writing the BOM is optional. Overwriting the BOM with "+0" is discouraged (loss of the signature).
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="'Hi' in UTF-16 with a BOM. Little-endian: FF FE 48 00 69 00. Big-endian: FE FF 00 48 00 69. The decoder reads the first two bytes to pick the order, and both decode to 'Hi'."><title>'Hi' in UTF-16 with a BOM. Little-endian: FF FE 48 00 69 00. Big-endian: FE FF 00 48 00 69. The decoder reads the first two bytes to pick the order, and both decode to 'Hi'.</title><desc>The decoder reads the first two bytes, learns the byte order, then reads each following pair the right way round.</desc>
<defs><marker id="d013a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="22">'Hi'.encode('utf-16') on x86 (little-endian)</text><rect class="bxa" x="20" y="32" width="44" height="30"/><text class="mono" x="42" y="52" text-anchor="middle">FF</text><rect class="bxa" x="64" y="32" width="44" height="30"/><text class="mono" x="86" y="52" text-anchor="middle">FE</text><rect class="bx" x="108" y="32" width="44" height="30"/><text class="mono" x="130" y="52" text-anchor="middle">48</text><rect class="bx" x="152" y="32" width="44" height="30"/><text class="mono" x="174" y="52" text-anchor="middle">00</text><rect class="bx" x="196" y="32" width="44" height="30"/><text class="mono" x="218" y="52" text-anchor="middle">69</text><rect class="bx" x="240" y="32" width="44" height="30"/><text class="mono" x="262" y="52" text-anchor="middle">00</text><path class="ln" d="M24,68 V74 H104 V68"/><text class="s ac" x="64.0" y="90" text-anchor="middle">BOM</text><path class="ln" d="M112,68 V74 H192 V68"/><text class="s m" x="152.0" y="90" text-anchor="middle">H</text><path class="ln" d="M200,68 V74 H280 V68"/><text class="s m" x="240.0" y="90" text-anchor="middle">i</text><path class="la" d="M290,47 H326" marker-end="url(#d013a)"/><rect class="bxo" x="330" y="28" width="130" height="40" rx="6"/><text class="s" x="395" y="45" text-anchor="middle">FF FE: low first</text><text class="mono ok" x="395" y="62" text-anchor="middle">'Hi'</text>
<text class="s" x="20" y="124">big-endian, with BOM</text><rect class="bxa" x="20" y="134" width="44" height="30"/><text class="mono" x="42" y="154" text-anchor="middle">FE</text><rect class="bxa" x="64" y="134" width="44" height="30"/><text class="mono" x="86" y="154" text-anchor="middle">FF</text><rect class="bx" x="108" y="134" width="44" height="30"/><text class="mono" x="130" y="154" text-anchor="middle">00</text><rect class="bx" x="152" y="134" width="44" height="30"/><text class="mono" x="174" y="154" text-anchor="middle">48</text><rect class="bx" x="196" y="134" width="44" height="30"/><text class="mono" x="218" y="154" text-anchor="middle">00</text><rect class="bx" x="240" y="134" width="44" height="30"/><text class="mono" x="262" y="154" text-anchor="middle">69</text><path class="ln" d="M24,170 V176 H104 V170"/><text class="s ac" x="64.0" y="192" text-anchor="middle">BOM</text><path class="ln" d="M112,170 V176 H192 V170"/><text class="s m" x="152.0" y="192" text-anchor="middle">H</text><path class="ln" d="M200,170 V176 H280 V170"/><text class="s m" x="240.0" y="192" text-anchor="middle">i</text><path class="la" d="M290,149 H326" marker-end="url(#d013a)"/><rect class="bxo" x="330" y="130" width="130" height="40" rx="6"/><text class="s" x="395" y="147" text-anchor="middle">FE FF: high first</text><text class="mono ok" x="395" y="164" text-anchor="middle">'Hi'</text>
</svg>
<figcaption>The decoder reads the first two bytes, learns the byte order, then reads each following pair the right way round.</figcaption>
</figure>

### Source 2: Python docs — codecs
**URL:** https://docs.python.org/3/library/codecs.html

- `codecs.BOM_UTF8` = `b'\xef\xbb\xbf'`. `codecs.BOM_UTF16_BE` = `b'\xfe\xff'`. `codecs.BOM_UTF16_LE` = `b'\xff\xfe'`.
- `utf-8-sig` codec: decodes the BOM if present, encodes the BOM if it's not there.
- **The "no, there is no BOM in the middle" rule:** A BOM can only appear at the start.
- `U+FEFF` is a nonspacing character after the first character in a text. It has meaning only as a signature.
- [checked]

### Source 3: UTF-8 BOM — Wikipedia
**URL:** https://en.wikipedia.org/wiki/Byte_order_mark (search-verified)

- The BOM is U+FEFF in all encodings.
- UTF-8 BOM: `EF BB BF`.
- UTF-16 BOM: `FE FF` (big-endian), `FF FE` (little-endian).
- UTF-32 BOM: `FF FE 00 00` (big-endian), `00 00 FE FF` (little-endian).
- BOM is used to identify the endianness of a byte stream.
- In UTF-8, the BOM is mostly unnecessary. It's a signature, not a byte-order hint.
- Old Mac and Unicode 1.0 compatibility: some tools wrote U+FEFF as the first character in a file (list style).
- [checked]

### Source 4: Python codecs — BOM handling
**URL:** https://docs.python.org/3/library/codecs.html#codec-drivers

- `utf-8-sig`: reads are decoded skipping the BOM; writes encode the BOM.
- `utf-16`, `utf-16-be`, `utf-16-le` have natural byte order markers.
- `utf-32`, `utf-32-be`, `utf-32-le` have natural byte order markers.
- The `BOM_UTF8`, `BOM_UTF16`, `BOM_UTF32` constants are the encoded signatures.
- `utf-8-sig` is used for encoding size (the BOM is 3 extra bytes).
- **The "sig" codec always adds the BOM on write.**
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 216" role="img" aria-label="'hi'.encode('utf-8-sig') gives EF BB BF 68 69. Decoding with utf-8 keeps the BOM as a hidden first character, 3 characters. Decoding with utf-8-sig drops it, 2 characters."><title>'hi'.encode('utf-8-sig') gives EF BB BF 68 69. Decoding with utf-8 keeps the BOM as a hidden first character, 3 characters. Decoding with utf-8-sig drops it, 2 characters.</title><desc>Plain utf-8 keeps the BOM as an invisible first character; utf-8-sig strips it on read.</desc>
<defs><marker id="d013b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d013c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="240" y="22" text-anchor="middle">'hi'.encode('utf-8-sig')</text>
<rect class="bxa" x="120" y="34" width="48" height="32"/><text class="mono" x="144" y="55" text-anchor="middle">EF</text>
<rect class="bxa" x="168" y="34" width="48" height="32"/><text class="mono" x="192" y="55" text-anchor="middle">BB</text>
<rect class="bxa" x="216" y="34" width="48" height="32"/><text class="mono" x="240" y="55" text-anchor="middle">BF</text>
<rect class="bx" x="264" y="34" width="48" height="32"/><text class="mono" x="288" y="55" text-anchor="middle">68</text>
<rect class="bx" x="312" y="34" width="48" height="32"/><text class="mono" x="336" y="55" text-anchor="middle">69</text>
<path class="ln" d="M124,72 V78 H260 V72"/><text class="s ac" x="192" y="92" text-anchor="middle">BOM</text>
<path class="lw" d="M200,98 L180,140" marker-end="url(#d013b)"/>
<path class="lo" d="M280,98 L300,140" marker-end="url(#d013c)"/>
<text class="s wa" x="20" y="118">.decode('utf-8')</text>
<text class="s ok" x="460" y="118" text-anchor="end">.decode('utf-8-sig')</text>
<rect class="bxw" x="20" y="144" width="200" height="56" rx="6"/><text class="mono" x="120" y="166" text-anchor="middle">'\ufeffhi'</text><text class="s wa" x="120" y="188" text-anchor="middle">3 chars: BOM kept</text>
<rect class="bxo" x="260" y="144" width="200" height="56" rx="6"/><text class="mono" x="360" y="166" text-anchor="middle">'hi'</text><text class="s ok" x="360" y="188" text-anchor="middle">2 chars: BOM gone</text>
</svg>
<figcaption>Plain utf-8 keeps the BOM as an invisible first character; utf-8-sig strips it on read.</figcaption>
</figure>

---

## The BOM Table

| Encoding | BOM | Endianness |
|---|---|---|
| UTF-8 | `EF BB BF` | None (signature) |
| UTF-16 BE | `FE FF` | Big-endian |
| UTF-16 LE | `FF FE` | Little-endian |
| UTF-32 BE | `FF FE 00 00` | Big-endian |
| UTF-32 LE | `00 00 FE FF` | Little-endian |

## The Truths

1. **A BOM is U+FEFF in all encodings.** It looks different when encoded.
2. **UTF-8 has no byte order.** A UTF-8 BOM is a signature, not a byte-order hint.
3. **UTF-16/UTF-32 need endianness detection.** The BOM is the standard way.
4. **Overwriting the BOM is lossy.** `"+0"` replaces the BOM.
5. **`utf-8-sig` always adds the BOM on write.** Don't use it for data streams.

## The Python API

- `codecs.BOM_UTF8` → `b'\xef\xbb\xbf'`
- `codecs.BOM_UTF16_BE` → `b'\xfe\xff'`
- `codecs.BOM_UTF16_LE` → `b'\xff\xfe'`
- `utf-8-sig` codec: decode skips BOM, encode adds BOM.
- Reading a file with a BOM: `open('f.txt', 'r', encoding='utf-8-sig')` or `open('f.txt', 'rb', encoding='utf-8')` then check `leading 3 bytes == EF BB BF`.

## Next targets

- 010: Surrogates and UTF-16 (astral chars)
- 011: Python str and bytes (CPython internals)

---

<!-- Continue appending research findings as we go -->
