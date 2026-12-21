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

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Text mode open returns a TextIOWrapper that decodes bytes from a BufferedReader, which reads bytes from a FileIO, which reads the disk. Binary mode open returns the BufferedReader directly, so you get bytes."><title>Text mode open returns a TextIOWrapper that decodes bytes from a BufferedReader, which reads bytes from a FileIO, which reads the disk. Binary mode open returns the BufferedReader directly, so you get bytes.</title><desc>Text mode is binary mode plus one more layer: the TextIOWrapper on top is the only place where bytes turn into str.</desc>
<defs><marker id="d021a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d021b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What open() hands you</text>
<text class="s mono" x="40" y="48">open(f, 'r', encoding=…)</text>
<text class="s mono" x="280" y="48">open(f, 'rb')</text>
<rect class="bxa" x="40" y="60" width="180" height="46" rx="6"/>
<text x="130" y="80" text-anchor="middle">TextIOWrapper</text>
<text class="s ac" x="130" y="98" text-anchor="middle">decode → str</text>
<rect class="bx" x="40" y="140" width="180" height="46" rx="6"/>
<text x="130" y="160" text-anchor="middle">BufferedReader</text>
<text class="s m" x="130" y="178" text-anchor="middle">.buffer</text>
<rect class="bxo" x="280" y="140" width="180" height="46" rx="6"/>
<text x="370" y="160" text-anchor="middle">BufferedReader</text>
<text class="s ok" x="370" y="178" text-anchor="middle">gives bytes</text>
<rect class="bx" x="40" y="220" width="180" height="46" rx="6"/>
<text x="130" y="240" text-anchor="middle">FileIO</text>
<text class="s m" x="130" y="258" text-anchor="middle">.raw, OS reads</text>
<rect class="bx" x="280" y="220" width="180" height="46" rx="6"/>
<text x="370" y="240" text-anchor="middle">FileIO</text>
<text class="s m" x="370" y="258" text-anchor="middle">.raw, OS reads</text>
<rect class="bx dash" x="40" y="298" width="420" height="30" rx="6"/>
<text class="s m" x="250" y="318" text-anchor="middle">bytes on disk</text>
<path class="ln" d="M130,296 V270" marker-end="url(#d021a)"/>
<path class="ln" d="M370,296 V270" marker-end="url(#d021a)"/>
<path class="ln" d="M130,218 V190" marker-end="url(#d021a)"/><text class="s m" x="140" y="208">bytes</text>
<path class="ln" d="M370,218 V190" marker-end="url(#d021a)"/><text class="s m" x="380" y="208">bytes</text>
<path class="la" d="M130,138 V110" marker-end="url(#d021b)"/><text class="s ac" x="140" y="128">bytes</text>
</svg>
<figcaption>Text mode is binary mode plus one more layer: the TextIOWrapper on top is the only place where bytes turn into str.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The bytes EF BB BF 68 69 decoded with utf-8 give the str U+FEFF h i, with the BOM left in. Decoded with utf-8-sig they give 'hi'. Encoding 'hi' with utf-8-sig writes EF BB BF 68 69."><title>The bytes EF BB BF 68 69 decoded with utf-8 give the str U+FEFF h i, with the BOM left in. Decoded with utf-8-sig they give 'hi'. Encoding 'hi' with utf-8-sig writes EF BB BF 68 69.</title><desc>Plain utf-8 keeps the BOM as an invisible U+FEFF at the start of the text; utf-8-sig strips it on read and adds it on write.</desc>
<defs><marker id="d021e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d021f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same bytes, two decoders</text>
<rect class="bxa" x="130" y="38" width="44" height="28"/><text class="s mono" x="152" y="57" text-anchor="middle">EF</text><rect class="bxa" x="174" y="38" width="44" height="28"/><text class="s mono" x="196" y="57" text-anchor="middle">BB</text><rect class="bxa" x="218" y="38" width="44" height="28"/><text class="s mono" x="240" y="57" text-anchor="middle">BF</text><rect class="bx" x="262" y="38" width="44" height="28"/><text class="s mono" x="284" y="57" text-anchor="middle">68</text><rect class="bx" x="306" y="38" width="44" height="28"/><text class="s mono" x="328" y="57" text-anchor="middle">69</text>
<text class="s ac" x="196" y="84" text-anchor="middle">BOM</text>
<text class="s m" x="306" y="84" text-anchor="middle">'hi'</text>
<path class="lw" d="M232,94 L130,130" marker-end="url(#d021e)"/>
<path class="lo" d="M248,94 L360,130" marker-end="url(#d021f)"/>
<text class="s mono wa" x="120" y="114" text-anchor="end">'utf-8'</text>
<text class="s mono ok" x="352" y="114">'utf-8-sig'</text>
<rect class="bxw" x="20" y="134" width="200" height="44" rx="6"/>
<text class="mono" x="120" y="154" text-anchor="middle">'\ufeffhi'</text>
<text class="s wa" x="120" y="170" text-anchor="middle">BOM kept as a char</text>
<rect class="bxo" x="260" y="134" width="200" height="44" rx="6"/>
<text class="mono" x="360" y="154" text-anchor="middle">'hi'</text>
<text class="s ok" x="360" y="170" text-anchor="middle">BOM skipped</text>
<text class="s m" x="20" y="214">write side:</text>
<text class="s mono" x="20" y="236">'hi'.encode('utf-8-sig')</text>
<text class="s mono" x="20" y="258">→ b'\xef\xbb\xbfhi'  (adds the BOM)</text>
</svg>
<figcaption>Plain utf-8 keeps the BOM as an invisible U+FEFF at the start of the text; utf-8-sig strips it on read and adds it on write.</figcaption>
</figure>

## The Incremental Truth

- `TextIOWrapper` uses incremental decoders internally.
- `f.read(n)` never splits a character.
- Reading in chunks requires charset detection (next topic).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The bytes 63 61 66 C3 A9 21 for 'café!' are split into two chunks between C3 and A9. Decoding chunk 1 alone raises UnicodeDecodeError. The incremental decoder returns 'caf' and keeps C3, then returns 'é!' with chunk 2."><title>The bytes 63 61 66 C3 A9 21 for 'café!' are split into two chunks between C3 and A9. Decoding chunk 1 alone raises UnicodeDecodeError. The incremental decoder returns 'caf' and keeps C3, then returns 'é!' with chunk 2.</title><desc>A plain decode fails on a half character; the incremental decoder holds the leftover byte until the next chunk completes it.</desc>
<defs><marker id="d021c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d021d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A chunk edge cuts 'é' in half</text>
<rect class="bx" x="40" y="40" width="44" height="28"/><text class="s mono" x="62" y="59" text-anchor="middle">63</text><rect class="bx" x="84" y="40" width="44" height="28"/><text class="s mono" x="106" y="59" text-anchor="middle">61</text><rect class="bx" x="128" y="40" width="44" height="28"/><text class="s mono" x="150" y="59" text-anchor="middle">66</text><rect class="bxa" x="172" y="40" width="44" height="28"/><text class="s mono" x="194" y="59" text-anchor="middle">C3</text><rect class="bxa" x="236" y="40" width="44" height="28"/><text class="s mono" x="258" y="59" text-anchor="middle">A9</text><rect class="bx" x="280" y="40" width="44" height="28"/><text class="s mono" x="302" y="59" text-anchor="middle">21</text>
<path class="lw dash" d="M226,32 V78"/>
<text class="s m" x="128" y="88" text-anchor="middle">chunk 1</text>
<text class="s m" x="280" y="88" text-anchor="middle">chunk 2</text>
<text class="s ac" x="340" y="59">C3 A9 = é</text>
<text class="s wa" x="20" y="124">plain bytes.decode on chunk 1:</text>
<rect class="bxw" x="20" y="132" width="440" height="30" rx="5"/>
<text class="s wa" x="240" y="152" text-anchor="middle">UnicodeDecodeError: unexpected end of data</text>
<text class="s ac" x="20" y="196">incremental decoder (what TextIOWrapper uses):</text>
<rect class="bx" x="20" y="206" width="150" height="30" rx="5"/><text class="s mono" x="95" y="226" text-anchor="middle">decode(chunk 1)</text>
<path class="la" d="M170,221 H196" marker-end="url(#d021c)"/>
<rect class="bxo" x="200" y="206" width="70" height="30" rx="5"/><text class="mono ok" x="235" y="226" text-anchor="middle">'caf'</text>
<text class="s ac" x="282" y="226">keeps C3 for later</text>
<rect class="bx" x="20" y="250" width="150" height="30" rx="5"/><text class="s mono" x="95" y="270" text-anchor="middle">decode(chunk 2)</text>
<path class="la" d="M170,265 H196" marker-end="url(#d021c)"/>
<rect class="bxo" x="200" y="250" width="70" height="30" rx="5"/><text class="mono ok" x="235" y="270" text-anchor="middle">'é!'</text>
<text class="s m" x="282" y="270">C3 + A9 joined</text>
</svg>
<figcaption>A plain decode fails on a half character; the incremental decoder holds the leftover byte until the next chunk completes it.</figcaption>
</figure>

## The Grok

Text mode = str in/str out. Binary mode = bytes in/bytes out. There is no third option. The encoding decides what bytes mean.

## Next targets

- 015: What Is an Object, Really? (from the next tree group)

---

<!-- Continue appending research findings as we go -->
