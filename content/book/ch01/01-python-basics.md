# Python Basics

*Bits & Bytes · Objects · Data Structures · DataLoader · Overloading · Context Managers*

## Idea
Computers store only bytes. This section shows how text and numbers become bytes, what a Python object really is, how the four containers work inside, and how DataLoader, operators, closures and context managers build on that.

## Picture
```mermaid
flowchart LR
    accTitle: Python Basics
    accDescr: Flowchart: Bits and bytes; UTF-8 text; IEEE 754 floats; PyObject on heap; Names point to objects; list, set, dict, tuple; ...
  A["Bits and bytes"] --> B["UTF-8 text"]
  A --> C["IEEE 754 floats"]
  B --> D["PyObject on heap"]
  C --> D
  D --> E["Names point to objects"]
  E --> F["list, set, dict, tuple"]
  F --> G["DataLoader: lazy batches"]
  D --> H["Dunder methods: operators"]
  H --> I["Functions and closures"]
  I --> J["Context managers: with"]
```

## UTF-8 — How Text Becomes Bytes

Integers, floats: CPU handles natively. Text is different. Character isn't a number in hardware sense; CPU has no idea what "A" is. Everything is bytes. Every character must map to byte sequence. Encoding that rules modern internet — appears constantly in ML preprocessing, file I/O, tokenizer code — is **UTF-8**.

### The Problem: 256 Slots Aren't Enough

**ASCII** (1963) solved original problem: map English alphabet, digits, control chars to 7-bit codes. 128 slots — enough for teletype. Extended ASCII stretched to 8 bits (256 slots) for Western European accented chars. Then rest of world showed up: Arabic, Chinese, Japanese, Korean, Cyrillic, emoji, math symbols. Over 140,000 chars in use today. One byte cannot hold them.

Solution: **Unicode** — universal catalog assigning every character a *code point*: integer in range U+0000 to U+10FFFF (~1.1M slots, ~150K assigned). Unicode answers "what number does this character get?" Not "how to store in memory?" That's where **UTF-8** comes in.

### UTF-8: Variable-Width Encoding

UTF-8 (designed by Ken Thompson and Rob Pike in 1992, on a placemat in a New Jersey diner) encodes each code point as 1–4 bytes using self-describing bit pattern. Key insight: first byte tells you total byte count.

| **Code point range** | **Byte pattern** | **Payload bits** | **Example** |
|---|---|---|---|
| `U+0000 – U+007F` | `0xxxxxxx` | `7 bits` | `'A' → 0x41` |
| `U+0080 – U+07FF` | `110xxxxx 10xxxxxx` | `11 bits` | `'é' → 0xC3 0xA9` |
| `U+0800 – U+FFFF` | `1110xxxx 10xxxxxx 10xxxxxx` | `16 bits` | `'€' → 0xE2 0x82 0xAC` |
| `U+10000 – U+10FFFF` | `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` | `21 bits` | `'😀' → 0xF0 0x9F 0x98 0x80` |

*UTF-8 encoding table. Leading 1s in byte 1 = total byte count. Continuation bytes always start with `10`.*

Bit pattern is self-synchronizing by design. Land mid-stream in UTF-8 file — always tell start byte vs continuation byte: **start bytes** begin with `0` (ASCII) or `11`; **continuation bytes** always begin with `10`. Scan backwards from any position to find character boundary. UTF-16 lacks this for two-unit sequences — one of many reasons UTF-8 won.

Concrete example: Euro sign **€** = code point U+20AC (decimal 8364). Binary: `0010 0000 1010 1100` — 14 significant bits → 3-byte range. Packing into `1110xxxx 10xxxxxx 10xxxxxx` template:

```text
Code point:  U+20AC = 0010 0000 1010 1100
Split:       xxxx = 0010 | xxxxxx = 000010 | xxxxxx = 101100
Bytes:       1110 0010 | 10 000010 | 10 101100
             = 0xE2     | 0x82      | 0xAC
```

Peel off framing bits (`1110`, `10`, `10`) and you recover original code point. That's all text editor, HTTP server, Python runtime do when handling non-ASCII text.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="The 16 bits of U+20AC split into 4, 6 and 6 bits. Each group goes into one byte after the frame bits 1110, 10 and 10, giving 0xE2 0x82 0xAC."><title>The 16 bits of U+20AC split into 4, 6 and 6 bits. Each group goes into one byte after the frame bits 1110, 10 and 10, giving 0xE2 0x82 0xAC.</title><desc>The € code point is cut into 4 + 6 + 6 payload bits; each byte adds its frame bits in front.</desc>
<defs><marker id="b0101aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="24">€ = U+20AC = 0010 0000 1010 1100</text>
<rect class="bxa" x="60" y="44" width="70" height="32" rx="5"/>
<text class="mono" x="95" y="64.9" text-anchor="middle">0010</text>
<rect class="bxa" x="195" y="44" width="90" height="32" rx="5"/>
<text class="mono" x="240" y="64.9" text-anchor="middle">000010</text>
<rect class="bxa" x="340" y="44" width="90" height="32" rx="5"/>
<text class="mono" x="385" y="64.9" text-anchor="middle">101100</text>
<path class="la" d="M95,78 V122" marker-end="url(#b0101aa)"/>
<text class="s m" x="103" y="104">4 bits</text>
<path class="la" d="M240,78 V122" marker-end="url(#b0101aa)"/>
<text class="s m" x="248" y="104">6 bits</text>
<path class="la" d="M385,78 V122" marker-end="url(#b0101aa)"/>
<text class="s m" x="393" y="104">6 bits</text>
<rect class="bx" x="30" y="124" width="130" height="40" rx="5"/>
<text class="mono wa" x="57.2" y="149">1110</text>
<text class="mono ac" x="99.2" y="149">0010</text>
<rect class="bx" x="175" y="124" width="130" height="40" rx="5"/>
<text class="mono wa" x="202.2" y="149">10</text>
<text class="mono ac" x="227.4" y="149">000010</text>
<rect class="bx" x="320" y="124" width="130" height="40" rx="5"/>
<text class="mono wa" x="347.2" y="149">10</text>
<text class="mono ac" x="372.4" y="149">101100</text>
<text class="mono ok" x="95" y="188" text-anchor="middle">0xE2</text>
<text class="mono ok" x="240" y="188" text-anchor="middle">0x82</text>
<text class="mono ok" x="385" y="188" text-anchor="middle">0xAC</text>
<text class="s wa" x="30" y="220">frame bits</text>
<text class="s ac" x="118" y="220">payload bits</text>
<text class="s m" x="30" y="246">1110 = start of a 3-byte char; 10 = continuation</text>
</svg>
<figcaption>The € code point is cut into 4 + 6 + 6 payload bits; each byte adds its frame bits in front.</figcaption>
</figure>

### Python: str Is Not Bytes

Python 3 made clean separation Python 2 bungled: `str` = sequence of Unicode *code points*. `bytes` = sequence of raw octets. Completely different types. Move between them: **encode** (str → bytes) or **decode** (bytes → str), always specify encoding.

```python
s = "café"          # str: 4 code points — U+0063 U+0061 U+0066 U+00E9
b = s.encode("utf-8")
print(b)            # b'caf\xc3\xa9'   — 5 bytes (é is 2 bytes in UTF-8)
print(len(s))       # 4  (code points)
print(len(b))       # 5  (bytes)

# Decode back
print(b.decode("utf-8"))   # 'café'

# Wrong encoding → garbage or error
b.decode("latin-1")        # 'cafÃ©'  — bit pattern reinterpreted incorrectly
b.decode("ascii")          # UnicodeDecodeError: byte 0xc3 out of range
```

`len()` discrepancy — 4 chars but 5 bytes — source of ML preprocessing bugs. Naive `text[:max_len]` truncation operates on bytes, not chars. Can cut multi-byte sequence in half → invalid UTF-8. Always decode to `str` first, operate on code points, encode back if needed.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The str cafe-acute has 4 code points. UTF-8 turns them into 5 bytes because e-acute needs 2 bytes. Cutting the bytes after 4 leaves 0xC3 alone, which is invalid."><title>The str cafe-acute has 4 code points. UTF-8 turns them into 5 bytes because e-acute needs 2 bytes. Cutting the bytes after 4 leaves 0xC3 alone, which is invalid.</title><desc>One é is one code point but two bytes, so a cut by bytes can split a character.</desc>
<defs><marker id="b0101ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">str: code points</text>
<rect class="bxa" x="40" y="32" width="56" height="34" rx="5"/>
<text class="l" x="68" y="55" text-anchor="middle">c</text>
<text class="s m" x="68" y="82" text-anchor="middle">U+0063</text>
<rect class="bxa" x="110" y="32" width="56" height="34" rx="5"/>
<text class="l" x="138" y="55" text-anchor="middle">a</text>
<text class="s m" x="138" y="82" text-anchor="middle">U+0061</text>
<rect class="bxa" x="180" y="32" width="56" height="34" rx="5"/>
<text class="l" x="208" y="55" text-anchor="middle">f</text>
<text class="s m" x="208" y="82" text-anchor="middle">U+0066</text>
<rect class="bxa" x="250" y="32" width="56" height="34" rx="5"/>
<text class="l" x="278" y="55" text-anchor="middle">é</text>
<text class="s m" x="278" y="82" text-anchor="middle">U+00E9</text>
<text class="ac" x="392" y="54">len = 4</text>
<path class="ln" d="M68,88 V122" marker-end="url(#b0101ba)"/>
<path class="ln" d="M138,88 V122" marker-end="url(#b0101ba)"/>
<path class="ln" d="M208,88 V122" marker-end="url(#b0101ba)"/>
<path class="ln" d="M278,88 V122" marker-end="url(#b0101ba)"/>
<path class="ln" d="M278,94 L346,122" marker-end="url(#b0101ba)"/>
<text class="s m" x="20" y="108">encode</text>
<rect class="bx" x="40" y="124" width="56" height="34" rx="5"/>
<text class="mono s" x="68" y="145.2" text-anchor="middle">0x63</text>
<rect class="bx" x="110" y="124" width="56" height="34" rx="5"/>
<text class="mono s" x="138" y="145.2" text-anchor="middle">0x61</text>
<rect class="bx" x="180" y="124" width="56" height="34" rx="5"/>
<text class="mono s" x="208" y="145.2" text-anchor="middle">0x66</text>
<rect class="bxw" x="250" y="124" width="56" height="34" rx="5"/>
<text class="mono s" x="278" y="145.2" text-anchor="middle">0xC3</text>
<rect class="bxw" x="320" y="124" width="56" height="34" rx="5"/>
<text class="mono s" x="348" y="145.2" text-anchor="middle">0xA9</text>
<text class="wa" x="392" y="146">len = 5</text>
<path class="lw" d="M40,172 v8 h266 v-8"/>
<text class="s wa" x="173" y="200" text-anchor="middle">bytes[:4] keeps 0xC3 alone</text>
<text class="s wa" x="173" y="218" text-anchor="middle">→ invalid UTF-8</text>
<text class="s ok" x="20" y="242">Fix: slice the str (code points), then encode.</text>
</svg>
<figcaption>One é is one code point but two bytes, so a cut by bytes can split a character.</figcaption>
</figure>

#### BOM and UTF-16

Files sometimes have BOM (Byte Order Mark) — 2–3 byte header signaling encoding and byte order. UTF-8 BOM is `0xEF 0xBB 0xBF` — almost never needed (UTF-8 has no endianness issue) but Windows tools emit it. Use `encoding='utf-8-sig'` in Python to strip silently. UTF-16 *requires* BOM (or specify `utf-16-le` / `utf-16-be`) because each char is 2 bytes and byte order matters. UTF-8 is right default for all new work.

### Why This Matters for ML

UTF-8 appears in three places. First, **reading data**: always open text files with `open(path, encoding='utf-8')` (Python's default is locale-dependent on Windows — silent disaster on cloud servers). Second, **tokenizers**: BPE tokenizers like GPT-2 operate on UTF-8 bytes, not chars. Vocabulary maps byte sequences to token IDs.

`"byte_level": true` config = UTF-8 byte level — 256 byte values become base vocabulary. Third, **string length heuristics**: comparing lengths, measuring tokens, slicing context windows — always know whether counting code points or bytes.

```python
import json

# Reading a dataset — always specify encoding
with open("dataset.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

# Counting characters correctly
text = "こんにちは"   # 5 Japanese characters
print(len(text))                    # 5  (correct: code points)
print(len(text.encode("utf-8")))    # 15 (3 bytes each in UTF-8)

# Byte-level BPE: each byte is a valid "token" slot
vocab_base = {bytes([i]): i for i in range(256)}   # 256-entry base vocab
```

UTF-8 works invisibly until user submits emoji, or you concatenate `str` and `bytes`, or 512-token context window silently truncates Japanese mid-character. Understand bit layout → nothing mysterious. Just bytes with well-defined framing scheme.

### Floating-Point — Where Things Get Weird

Integers are clean — every integer has exact binary representation. Floats are different. Most ML precision bugs come from here.

**Floating-point** follows IEEE 754 (1985, updated 2008). Idea borrowed from scientific notation: instead of writing 6,022,000,000,000,000,000,000,000, scientists write 6.022 × 10^23. Computer does same in binary.

32-bit float (`float32`) has three fields:

```mermaid
flowchart LR
    accTitle: Floating-Point — Where Things Get Weird
    accDescr: Flowchart: S: sign 1 bit; EXPONENT 8 bits biased by 127; MANTISSA (fraction) 23 bits implicit leading 1; value = (-1)^S × 2^(E-127) × 1.mantissa
  S["S: sign<br/>1 bit"] --> E["EXPONENT<br/>8 bits<br/>biased by 127"] --> M["MANTISSA (fraction)<br/>23 bits<br/>implicit leading 1"]
  M --> V["value = (-1)^S × 2^(E-127) × 1.mantissa"]
```

**Sign bit** (1 bit): positive or negative. **Exponent** (8 bits): scale. **Mantissa** (aka **significand**/**fraction**, 23 bits): precision digits. Hidden trick: leading 1 before decimal is implicit (not stored) → effectively 24 bits of precision. Value: (-1)^sign × 2^(exponent - 127) × 1.mantissa.

Concrete example: **6.5** in float32:

6.5 in binary: `110.1` (4 + 2 + 0.5). Normalized: `1.101 × 2^2`. Sign bit: 0 (positive). Exponent: 2 + 127 = 129 = `10000001` (127 bias lets negative exponents work without separate sign). Mantissa: `10100000000000000000000` (`101` after implicit leading 1, padded with zeros).

<figure class="dg">
<svg viewBox="0 0 500 196" role="img" aria-label="Float32 bits of 6.5: sign 0, exponent 10000001 which is 129, mantissa 101 followed by zeros. Value is 2 to the power 2 times 1.625, which is 6.5."><title>Float32 bits of 6.5: sign 0, exponent 10000001 which is 129, mantissa 101 followed by zeros. Value is 2 to the power 2 times 1.625, which is 6.5.</title><desc>6.5 is 1.101 × 2² in binary: sign 0, exponent 2 + 127 = 129, mantissa 101 then zeros.</desc>
<text class="h" x="26" y="22">6.5 = 110.1₂ = 1.101₂ × 2²</text>
<rect class="bx" x="26" y="54" width="14" height="28"/>
<text class="s mono" x="33" y="73" text-anchor="middle">0</text>
<rect class="bxa" x="40" y="54" width="14" height="28"/>
<text class="s mono" x="47" y="73" text-anchor="middle">1</text>
<rect class="bxa" x="54" y="54" width="14" height="28"/>
<text class="s mono" x="61" y="73" text-anchor="middle">0</text>
<rect class="bxa" x="68" y="54" width="14" height="28"/>
<text class="s mono" x="75" y="73" text-anchor="middle">0</text>
<rect class="bxa" x="82" y="54" width="14" height="28"/>
<text class="s mono" x="89" y="73" text-anchor="middle">0</text>
<rect class="bxa" x="96" y="54" width="14" height="28"/>
<text class="s mono" x="103" y="73" text-anchor="middle">0</text>
<rect class="bxa" x="110" y="54" width="14" height="28"/>
<text class="s mono" x="117" y="73" text-anchor="middle">0</text>
<rect class="bxa" x="124" y="54" width="14" height="28"/>
<text class="s mono" x="131" y="73" text-anchor="middle">0</text>
<rect class="bxa" x="138" y="54" width="14" height="28"/>
<text class="s mono" x="145" y="73" text-anchor="middle">1</text>
<rect class="bxo" x="152" y="54" width="14" height="28"/>
<text class="s mono" x="159" y="73" text-anchor="middle">1</text>
<rect class="bxo" x="166" y="54" width="14" height="28"/>
<text class="s mono" x="173" y="73" text-anchor="middle">0</text>
<rect class="bxo" x="180" y="54" width="14" height="28"/>
<text class="s mono" x="187" y="73" text-anchor="middle">1</text>
<rect class="bx" x="194" y="54" width="14" height="28"/>
<text class="s mono" x="201" y="73" text-anchor="middle">0</text>
<rect class="bx" x="208" y="54" width="14" height="28"/>
<text class="s mono" x="215" y="73" text-anchor="middle">0</text>
<rect class="bx" x="222" y="54" width="14" height="28"/>
<text class="s mono" x="229" y="73" text-anchor="middle">0</text>
<rect class="bx" x="236" y="54" width="14" height="28"/>
<text class="s mono" x="243" y="73" text-anchor="middle">0</text>
<rect class="bx" x="250" y="54" width="14" height="28"/>
<text class="s mono" x="257" y="73" text-anchor="middle">0</text>
<rect class="bx" x="264" y="54" width="14" height="28"/>
<text class="s mono" x="271" y="73" text-anchor="middle">0</text>
<rect class="bx" x="278" y="54" width="14" height="28"/>
<text class="s mono" x="285" y="73" text-anchor="middle">0</text>
<rect class="bx" x="292" y="54" width="14" height="28"/>
<text class="s mono" x="299" y="73" text-anchor="middle">0</text>
<rect class="bx" x="306" y="54" width="14" height="28"/>
<text class="s mono" x="313" y="73" text-anchor="middle">0</text>
<rect class="bx" x="320" y="54" width="14" height="28"/>
<text class="s mono" x="327" y="73" text-anchor="middle">0</text>
<rect class="bx" x="334" y="54" width="14" height="28"/>
<text class="s mono" x="341" y="73" text-anchor="middle">0</text>
<rect class="bx" x="348" y="54" width="14" height="28"/>
<text class="s mono" x="355" y="73" text-anchor="middle">0</text>
<rect class="bx" x="362" y="54" width="14" height="28"/>
<text class="s mono" x="369" y="73" text-anchor="middle">0</text>
<rect class="bx" x="376" y="54" width="14" height="28"/>
<text class="s mono" x="383" y="73" text-anchor="middle">0</text>
<rect class="bx" x="390" y="54" width="14" height="28"/>
<text class="s mono" x="397" y="73" text-anchor="middle">0</text>
<rect class="bx" x="404" y="54" width="14" height="28"/>
<text class="s mono" x="411" y="73" text-anchor="middle">0</text>
<rect class="bx" x="418" y="54" width="14" height="28"/>
<text class="s mono" x="425" y="73" text-anchor="middle">0</text>
<rect class="bx" x="432" y="54" width="14" height="28"/>
<text class="s mono" x="439" y="73" text-anchor="middle">0</text>
<rect class="bx" x="446" y="54" width="14" height="28"/>
<text class="s mono" x="453" y="73" text-anchor="middle">0</text>
<rect class="bx" x="460" y="54" width="14" height="28"/>
<text class="s mono" x="467" y="73" text-anchor="middle">0</text>
<text class="s" x="33" y="46" text-anchor="middle">S</text>
<text class="s ac" x="96" y="46" text-anchor="middle">exp: 8 bits</text>
<text class="s" x="313" y="46" text-anchor="middle">mantissa: 23 bits</text>
<path class="ln" d="M41,88 v6 h110 v-6"/>
<text class="s ac" x="96" y="110" text-anchor="middle">129 = 2 + 127</text>
<path class="ln" d="M153,88 v6 h320 v-6"/>
<text class="s ok" x="313" y="110" text-anchor="middle">stores 101; leading 1 is hidden</text>
<text class="mono" x="26" y="144">value = (−1)⁰ × 2^(129−127) × 1.101₂</text>
<text class="mono ok" x="76.4" y="168">= 1 × 4 × 1.625 = 6.5</text>
<text class="s m" x="26" y="190">hex: 0x40D00000</text>
</svg>
<figcaption>6.5 is 1.101 × 2² in binary: sign 0, exponent 2 + 127 = 129, mantissa 101 then zeros.</figcaption>
</figure>

This has fundamental consequence that bites people daily:

```text
>>> 0.1 + 0.2
0.30000000000000004
```

0.1 in decimal = infinitely repeating fraction in binary (`0.0001100110011...`), like 1/3 = 0.333... in decimal. Mantissa stores only 23 bits (float32) or 52 bits (float64) → gets rounded. Error tiny but real. In ML, rounding errors accumulate over millions of gradient updates.

Common float types in ML:

| **Type** | **Bits** | **Exponent** | **Mantissa** | **Precision (decimal digits)** | **Range** |
|---|---|---|---|---|---|
| `float16` (half) | 16 | 5 | 10 | ~3.3 | ±65,504 |
| `bfloat16` | 16 | 8 | 7 | ~2.4 | ±3.4×10^38 |
| `float32` (single) | 32 | 8 | 23 | ~7.2 | ±3.4×10^38 |
| `float64` (double) | 64 | 11 | 52 | ~15.9 | ±1.8×10^308 |

`bfloat16` — Google Brain invented for deep learning. Same exponent range as `float32` (same magnitudes, critical for gradient spikes), but fewer mantissa bits (less precision). Tradeoff: lose small-digit precision but almost never overflow. Standard `float16` overflows at 65,504 — gradient spike pushes past that, loss becomes `inf`, then `NaN`, training run dead.

<figure class="dg">
<svg viewBox="0 0 500 312" role="img" aria-label="Bars of sign, exponent and mantissa bits for float16, bfloat16, float32 and float64. Bfloat16 and float32 share an 8-bit exponent, so they share the same range."><title>Bars of sign, exponent and mantissa bits for float16, bfloat16, float32 and float64. Bfloat16 and float32 share an 8-bit exponent, so they share the same range.</title><desc>Exponent bits set the range, mantissa bits set the precision; bfloat16 keeps the float32 exponent.</desc>
<rect class="bx" x="16" y="12" width="14" height="14"/>
<text class="s" x="36" y="24">sign</text>
<rect class="bxa" x="86" y="12" width="14" height="14"/>
<text class="s" x="106" y="24">exponent</text>
<rect class="bxo" x="186" y="12" width="14" height="14"/>
<text class="s" x="206" y="24">mantissa</text>
<text class="mono" x="16" y="64">float16</text>
<rect class="bx" x="96" y="50" width="5" height="20"/>
<rect class="bxa" x="101" y="50" width="25" height="20"/>
<rect class="bxo" x="126" y="50" width="50" height="20"/>
<text class="s wa" x="96" y="88">1+5+10 · max ±65,504 · ~3.3 digits</text>
<text class="mono" x="16" y="122">bfloat16</text>
<rect class="bx" x="96" y="108" width="5" height="20"/>
<rect class="bxa" x="101" y="108" width="40" height="20"/>
<rect class="bxo" x="141" y="108" width="35" height="20"/>
<text class="s" x="96" y="146">1+8+7 · max ±3.4×10³⁸ · ~2.4 digits</text>
<text class="mono" x="16" y="180">float32</text>
<rect class="bx" x="96" y="166" width="5" height="20"/>
<rect class="bxa" x="101" y="166" width="40" height="20"/>
<rect class="bxo" x="141" y="166" width="115" height="20"/>
<text class="s" x="96" y="204">1+8+23 · max ±3.4×10³⁸ · ~7.2 digits</text>
<text class="mono" x="16" y="238">float64</text>
<rect class="bx" x="96" y="224" width="5" height="20"/>
<rect class="bxa" x="101" y="224" width="55" height="20"/>
<rect class="bxo" x="156" y="224" width="260" height="20"/>
<text class="s" x="96" y="262">1+11+52 · max ±1.8×10³⁰⁸ · ~15.9 digits</text>
<text class="s ac" x="190" y="122">← same 8-bit exponent as float32</text>
<text class="s wa" x="16" y="296">float16 overflows past 65,504 → inf → NaN</text>
</svg>
<figcaption>Exponent bits set the range, mantissa bits set the precision; bfloat16 keeps the float32 exponent.</figcaption>
</figure>

Three IEEE 754 special values: `inf` (exponent all 1s, mantissa all 0s), `-inf`, `NaN` (exponent all 1s, any non-zero mantissa). `NaN` is only value in computing not equal to itself: `NaN != NaN` is `True`. By design — signals something went wrong.

```python
import torch
x = torch.tensor(1e38, dtype=torch.float16)
print(x)  # tensor(inf) — overflowed

y = torch.tensor(1e38, dtype=torch.bfloat16)
print(y)  # tensor(1.0000e+38) — same range as float32, no overflow
```

General rule in modern ML: train in `bfloat16` or mixed precision (`float32` master weights, `bfloat16` forward/backward), accumulate gradients in `float32`, quantize to `int8` or `int4` for inference. Optimal recipe changes with each GPU architecture.

### How Bytes Sit in Memory

Computer memory: long flat array of bytes, each with numeric address. 4-byte `float32` occupies four consecutive addresses. Quirk: which byte goes first?

**Big-endian**: most significant byte first. **Little-endian**: least significant byte first. Most modern CPUs (x86, ARM) use little-endian. Network protocols use big-endian. Rarely matters in Python — until reading binary model weight files from different architecture or interfacing with CUDA memory directly.

```python
import struct
val = 6.5
packed = struct.pack('f', val)    # pack as float32
print([f'0x{b:02x}' for b in packed])
# ['0x00', '0x00', '0xd0', '0x40'] — little-endian on x86
```

Raw material: bits grouped into bytes, interpreted as integers or floats by specific rules, at addresses in flat memory. Python doesn't expose this. No `malloc(4)`, no byte order in normal Python code. Python wraps every value in an *object*. Understanding what object *is* at C level — key to understanding Python behavior.

## What Is an Object, Really? — From C Structs to Python Names

Variables-as-boxes model is wrong in Python. Source of persistent production bugs. Need to go one level deeper — into C code Python is written in.

### CPython — The Interpreter You're Actually Running

Type `python` in terminal → running **CPython** — reference implementation, written in C. Other implementations exist (PyPy, Jython, GraalPy) but CPython ships by default, runs pip packages and PyTorch loops. Every Python object is C struct allocated on heap.

Root of everything: `PyObject`, C struct in `Include/object.h`. Every Python object — integers, strings, lists, custom classes, `None` — starts with this structure:

```c
// Simplified from CPython source (Include/object.h)
typedef struct _object {
    Py_ssize_t ob_refcnt;    // reference count
    PyTypeObject *ob_type;   // pointer to the type object
} PyObject;
```

Two fields. Every Python object begins with **reference count** (how many names point to it) and **type pointer** (tells Python what operations are supported). Python integer isn't raw 42 in register. It's `PyLongObject` — struct with `PyObject` header plus fields for actual numeric value:

```c
// Simplified from CPython source
typedef struct {
    PyObject ob_base;        // refcount + type pointer
    Py_ssize_t ob_size;      // number of "digits"
    uint32_t ob_digit[1];    // flexible array of 30-bit digits
} PyLongObject;
```

Python integers have no size limit — stored as arrays of "digits" that grow. 42 uses one digit. Thousands of decimal digits use hundreds. Tradeoff: 4-byte C integer takes ≥28 bytes in Python (`PyObject` header + size + digit + allocator overhead). That's cost of flexibility.

### Names Are Post-It Notes, Not Boxes

Here's how it all connects. When you write:

```python
a = [1, 2, 3]
```

Python does three things. Creates `PyListObject` on heap — C struct with `PyObject` header, pointer to array of `PyObject*` pointers, and length. Creates (or finds) `PyLongObject`s for 1, 2, 3. Binds *name* `a` — in current namespace dict (strings → object pointers) — to list object's address.

Name `a` doesn't *contain* list. It *points to* it. Post-it note on object, not box holding it. If you write:

```python
b = a
```

No copy. No new `PyListObject`. Name `b` points to same object as `a`. List's `ob_refcnt` goes from 1 to 2. Two names, one object.

```mermaid
flowchart LR
    accTitle: Names Are Post-It Notes, Not Boxes
    accDescr: Flowchart: NAMES (namespace dict); a; b; c; OBJECTS (heap); [1, 2] refcnt: 2 | id: 0x7f3...; ...
  subgraph N["NAMES (namespace dict)"]
    a["a"]
    b["b"]
    c["c"]
  end
  subgraph O["OBJECTS (heap)"]
    L1["[1, 2]<br/>refcnt: 2 | id: 0x7f3..."]
    L2["[1, 2, 3]<br/>refcnt: 1 | id: 0x7f4..."]
  end
  a --> L1
  b --> L1
  c --> L2
```

*b = a → both names point to the SAME PyListObject (refcnt incremented, no copy)*

*Python variables are **names** in namespace dict, pointing to `PyObject`structs on heap — not boxes holding values.*

Concrete experiment tracker example:

```python
best_run = results[1]       # {"lr": 0.001, "epochs": 20, "accuracy": 0.91}
alias = best_run
```

One dictionary exists. Single `PyDictObject` on heap. `best_run`, `alias`, `results[1]` — all store same pointer to that one dict. Modify through any name → every other name sees change:

```python
alias["accuracy"] = 0.95
print(best_run["accuracy"])  # 0.95 — same object, remember
```

This is **aliasing** — multiple names referring to same object. Verify with `id()`: in CPython returns memory address of underlying `PyObject`:

```python
print(id(best_run) == id(alias))  # True — same PyObject address
print(best_run is alias)          # True — 'is' checks identity, not equality
```

`is` checks if two names point to same C struct — **identity**. `==` checks same **value** (calls `__eq__`). Different questions. Separate dicts with identical contents: `==` True, `is` False.

### Why This Design? Why Not Boxes?

In C, variable *is* box — named memory region, fixed address, fixed size. `int x = 5;` allocates 4 stack bytes, writes 5 directly. `y = x` copies 4 bytes. Fast and memory-efficient, but type and size frozen at compile time.

Python chose differently. Everything heap-allocated `PyObject` referenced by name → dynamic typing (name `x` can point to int now, string later — type stored in object), automatic memory management (refcount hits zero → object freed, no `free()` calls), everything first-class (functions, classes, modules all passable objects). Cost: every integer carries 28+ byte wrapper. For orchestration language delegating heavy work to C/CUDA, tradeoff is worth it.

### Mutability — The Other Half of the Story

Not all objects allow content changes. Hard line: **mutable** types change in-place; **immutable** types create new object on any change.

Lists, dicts, sets: mutable. Integers, floats, strings, tuples: immutable. `x = 5; x = x + 1` — not modifying integer 5. Creating new integer 6, rebinding `x`. Old object 5 still exists (refcount drops by 1), freed when nothing points to it.

```python
a = [1, 2, 3]
print(id(a))       # 0x7f3... — address of the list object
a.append(4)
print(id(a))       # 0x7f3... — SAME address! Mutated in place.
s = "hello"
print(id(s))       # 0x7f4... — address of the string object
s = s + " world"
print(id(s))       # 0x7f5... — DIFFERENT address. New string created.
```

`x is None` is correct — never `x == None`. One `None` in all of Python — singleton `PyObject`. Identity check: pointer comparison (one CPU instruction). Equality check: calls `__eq__`, could do anything on custom class.

Complete foundation: every Python value is `PyObject` on heap, names are namespace dict entries storing pointers, mutability determines in-place change vs new object. Choice of list vs set vs dict isn't stylistic — it's mechanical. What's actually inside these containers?

## Data Structures — What's Actually Happening Inside the Four Containers

Four core container types. Choice isn't stylistic — real performance consequences rooted in C-level construction. 14-hour pipeline vs 20-minute one: list membership check vs set check. Not magic. Architecture.

```mermaid
flowchart TD
    accTitle: Data Structures — What's Actually Happening Inside the Four Containers
    accDescr: Flowchart: PYTHON CONTAINERS — WHAT LIVES INSIDE; LIST dynamic array [ptr, ptr, ptr, ...] index O(1) · append amortized O(1) search O(n) · insert O(n); DICT compact hash table ...
  T["PYTHON CONTAINERS — WHAT LIVES INSIDE"]
  T --> LIST["LIST<br/>dynamic array<br/>[ptr, ptr, ptr, ...]<br/>index O(1) · append amortized O(1)<br/>search O(n) · insert O(n)"]
  T --> DICT["DICT<br/>compact hash table<br/>hash(key) → index → value<br/>get / set / del O(1) avg<br/>preserves insertion order (3.7+)"]
  T --> SET["SET<br/>hash table (keys only)<br/>hash(elem) → slot<br/>membership O(1) avg<br/>no duplicates · no ordering"]
  T --> TUPLE["TUPLE<br/>fixed-size array 🔒"]
```

### List — A Dynamic Array of Pointers

Python `list` is not linked list. It's **dynamic array** — contiguous memory block holding *pointers* to `PyObject`s. C struct:

```c
// Simplified from CPython (Include/cpython/listobject.h)
typedef struct {
    PyObject ob_base;
    Py_ssize_t ob_size;       // current number of elements
    PyObject **ob_item;       // pointer to array of PyObject pointers
    Py_ssize_t allocated;     // capacity of the array
} PyListObject;
```

Key field: `ob_item` — pointer to C array of `PyObject*` pointers. Each pointer 8 bytes (64-bit). Elements live elsewhere on heap; list stores only addresses. Indexing O(1): compute `ob_item + (i × 8)`, dereference. One multiply, one memory access.

Appending is clever. Array fills → Python **over-allocates**: 0, 4, 8, 16, 24, 32, 40, 52, 64, ... Each resize allocates more than needed → future appends skip allocation. `append` is **amortized O(1)** — O(1) on average, occasional resize copies entire array.

Searching — `if x in my_list` — is O(n). Walk every pointer, dereference, call `__eq__`. Million elements = million dereferences and comparisons. That 14-hour deduplication pipeline: `if item in seen_list` inside loop over millions of items = O(n) × O(n) = O(n²).

### Set — A Hash Table That Changes Everything

Python `set` is **hash table** — same structure that makes dicts fast, but keys only, no values. Why `if x in my_set` is O(1) while `if x in my_list` is O(n): hashing.

**Hash function** maps hashable object to integer. Python's `hash()`: `hash("hello")` → large integer, `hash(42)` → 42, `hash((1, 2))` → integer. Hash computed from content. Equal values → same hash (required). Different objects *can* share hash = **collision** (pigeonhole principle: infinite values mapped to finite integers).

Set uses hashing for O(1) lookup. Maintains array of slots (8 to start). Add element: compute `hash(element) % num_slots` → slot index → store pointer. Check `element in my_set`: same hash → same slot → check equality. No scanning. One hash computation, one (or few, on collision) slot checks.

```text
# What "x in my_set" actually does under the hood:
# 1. Compute hash(x) → some integer, say 738291
# 2. Compute 738291 % table_size → slot index, say 3
# 3. Look at slot 3:
#    - Empty? → x is not in the set. Done.
#    - Occupied? → Compare stored element with x using ==
#      - Equal? → x IS in the set. Done.
#      - Not equal? → Collision. Probe next slot. Repeat.
```

Collision (two elements same slot): Python uses **open addressing** — probes next slots until empty found. Table stays under 2/3 full (CPython resizes then). Expected probes constant → average lookup O(1).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top: checking x in a list compares x with every item, one by one, O(n). Bottom: checking x in a set hashes x to 738291, takes it mod 8 to get slot 3, and checks only that slot, O(1) on average."><title>Top: checking x in a list compares x with every item, one by one, O(n). Bottom: checking x in a set hashes x to 738291, takes it mod 8 to get slot 3, and checks only that slot, O(1) on average.</title><desc>A list compares x with every item; a set computes one slot from hash(x) and looks only there.</desc>
<defs><marker id="b0101ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0101eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">x in my_list: compare every item</text>
<rect class="bxw" x="20" y="34" width="48" height="30" rx="5"/>
<text class="s mono" x="44" y="53.2" text-anchor="middle">p0</text>
<rect class="bxw" x="72" y="34" width="48" height="30" rx="5"/>
<text class="s mono" x="96" y="53.2" text-anchor="middle">p1</text>
<rect class="bxw" x="124" y="34" width="48" height="30" rx="5"/>
<text class="s mono" x="148" y="53.2" text-anchor="middle">p2</text>
<rect class="bxw" x="176" y="34" width="48" height="30" rx="5"/>
<text class="s mono" x="200" y="53.2" text-anchor="middle">p3</text>
<rect class="bxw" x="228" y="34" width="48" height="30" rx="5"/>
<text class="s mono" x="252" y="53.2" text-anchor="middle">p4</text>
<rect class="bxw" x="280" y="34" width="48" height="30" rx="5"/>
<text class="s mono" x="304" y="53.2" text-anchor="middle">p5</text>
<rect class="bxw" x="332" y="34" width="48" height="30" rx="5"/>
<text class="s mono" x="356" y="53.2" text-anchor="middle">p6</text>
<rect class="bx" x="384" y="34" width="48" height="30" rx="5"/>
<text class="s mono" x="408" y="53.2" text-anchor="middle">p7</text>
<path class="lw" d="M44,72 C120,96 330,96 408,72" marker-end="url(#b0101ea)"/>
<text class="s wa" x="226" y="104" text-anchor="middle">== on each, one by one</text>
<text class="s wa" x="20" y="128">O(n): 1M items → up to 1M compares</text>
<line class="gr" x1="20" y1="142" x2="460" y2="142"/>
<text class="h" x="20" y="166">x in my_set: jump to one slot</text>
<rect class="bxa" x="20" y="178" width="40" height="32" rx="5"/>
<text class="mono" x="40" y="198.9" text-anchor="middle">x</text>
<rect class="bxa" x="84" y="178" width="150" height="32" rx="5"/>
<text class="s mono" x="159" y="198.2" text-anchor="middle">hash(x) = 738291</text>
<rect class="bxa" x="258" y="178" width="140" height="32" rx="5"/>
<text class="s mono" x="328" y="198.2" text-anchor="middle">738291 % 8 = 3</text>
<path class="la" d="M60,194 H82" marker-end="url(#b0101eb)"/>
<path class="la" d="M234,194 H256" marker-end="url(#b0101eb)"/>
<rect class="bx" x="20" y="242" width="48" height="30" rx="5"/>
<text class="s m" x="44" y="261.2" text-anchor="middle"></text>
<text class="s m" x="44" y="288" text-anchor="middle">0</text>
<rect class="bx" x="72" y="242" width="48" height="30" rx="5"/>
<text class="s m" x="96" y="261.2" text-anchor="middle">obj</text>
<text class="s m" x="96" y="288" text-anchor="middle">1</text>
<rect class="bx" x="124" y="242" width="48" height="30" rx="5"/>
<text class="s m" x="148" y="261.2" text-anchor="middle">obj</text>
<text class="s m" x="148" y="288" text-anchor="middle">2</text>
<rect class="bxo" x="176" y="242" width="48" height="30" rx="5"/>
<text class="s mono" x="200" y="261.2" text-anchor="middle">x?</text>
<text class="s m" x="200" y="288" text-anchor="middle">3</text>
<rect class="bx" x="228" y="242" width="48" height="30" rx="5"/>
<text class="s m" x="252" y="261.2" text-anchor="middle"></text>
<text class="s m" x="252" y="288" text-anchor="middle">4</text>
<rect class="bx" x="280" y="242" width="48" height="30" rx="5"/>
<text class="s m" x="304" y="261.2" text-anchor="middle">obj</text>
<text class="s m" x="304" y="288" text-anchor="middle">5</text>
<rect class="bx" x="332" y="242" width="48" height="30" rx="5"/>
<text class="s m" x="356" y="261.2" text-anchor="middle"></text>
<text class="s m" x="356" y="288" text-anchor="middle">6</text>
<rect class="bx" x="384" y="242" width="48" height="30" rx="5"/>
<text class="s m" x="408" y="261.2" text-anchor="middle">obj</text>
<text class="s m" x="408" y="288" text-anchor="middle">7</text>
<path class="la" d="M328,210 V226 H200 V240" marker-end="url(#b0101eb)"/>
<text class="s ok" x="20" y="312">O(1) average: 1 hash, 1 slot (+ next slots on collision)</text>
</svg>
<figcaption>A list compares x with every item; a set computes one slot from hash(x) and looks only there.</figcaption>
</figure>

Tradeoff: only **hashable** objects in set — immutable types (integers, strings, tuples of hashable elements). Lists: mutable → unhashable. Mutate list after adding → hash changes → set loses it. Python prevents this.

```python
# The 14-hour pipeline fix:
seen_list = []                    # O(n) membership check
seen_set = set()                  # O(1) membership check

for item in million_items:
    if item not in seen_set:      # O(1) — hash, jump, done
        seen_set.add(item)
        process(item)
```

O(n²) vs O(n). 14 hours vs 20 minutes.

### Dict — A Hash Table with Values Attached

Python `dict` = set storing key-value pairs. Since Python 3.7: preserves insertion order. CPython achieves this with **compact dictionary** design (Python 3.6+):

Two arrays: **hash table** (sparse array of indices) and **dense array** of `(hash, key, value)` entries in insertion order. `d["lr"]`: compute `hash("lr")` → sparse table → dense array index → key-value pair. O(1) average.

```text
# What d["lr"] = 0.01 does internally:
# 1. hash("lr") → 2847291
# 2. 2847291 % sparse_size → slot 5 in hash table
# 3. sparse[5] = 0  (index into dense array)
# 4. dense[0] = (2847291, "lr", 0.01)
#
# Lookup d["lr"]:
# 1. hash("lr") → 2847291
# 2. 2847291 % sparse_size → slot 5
# 3. sparse[5] = 0 → check dense[0].key == "lr" → yes!
# 4. Return dense[0].value → 0.01
```

Compact design uses ~25% less memory than pre-3.6: sparse table stores small integers (indices) not full entries, dense array has no gaps.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="d lookup of key lr: hash gives 2847291, which picks slot 5 of the sparse index table. Slot 5 holds 0, which points to entry 0 of the dense array: hash, key lr, value 0.01."><title>d lookup of key lr: hash gives 2847291, which picks slot 5 of the sparse index table. Slot 5 holds 0, which points to entry 0 of the dense array: hash, key lr, value 0.01.</title><desc>The sparse table holds only small indices; the dense array holds the real entries in insertion order.</desc>
<defs><marker id="b0101fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0101fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="16" y="14" width="80" height="32" rx="5"/>
<text class="s mono" x="56" y="34.2" text-anchor="middle">d["lr"]</text>
<rect class="bxa" x="120" y="14" width="180" height="32" rx="5"/>
<text class="s mono" x="210" y="34.2" text-anchor="middle">hash("lr") = 2847291</text>
<rect class="bxa" x="324" y="14" width="140" height="32" rx="5"/>
<text class="s mono" x="394" y="34.2" text-anchor="middle">% size → slot 5</text>
<path class="la" d="M96,30 H118" marker-end="url(#b0101fa)"/>
<path class="la" d="M300,30 H322" marker-end="url(#b0101fa)"/>
<text class="s m" x="16" y="80">sparse index table (small ints)</text>
<rect class="bx" x="16" y="88" width="40" height="30" rx="5"/>
<text class="mono" x="36" y="107.9" text-anchor="middle">–</text>
<text class="s m" x="36" y="134" text-anchor="middle">0</text>
<rect class="bx" x="60" y="88" width="40" height="30" rx="5"/>
<text class="mono" x="80" y="107.9" text-anchor="middle">–</text>
<text class="s m" x="80" y="134" text-anchor="middle">1</text>
<rect class="bx" x="104" y="88" width="40" height="30" rx="5"/>
<text class="mono" x="124" y="107.9" text-anchor="middle">1</text>
<text class="s m" x="124" y="134" text-anchor="middle">2</text>
<rect class="bx" x="148" y="88" width="40" height="30" rx="5"/>
<text class="mono" x="168" y="107.9" text-anchor="middle">–</text>
<text class="s m" x="168" y="134" text-anchor="middle">3</text>
<rect class="bx" x="192" y="88" width="40" height="30" rx="5"/>
<text class="mono" x="212" y="107.9" text-anchor="middle">–</text>
<text class="s m" x="212" y="134" text-anchor="middle">4</text>
<rect class="bxa" x="236" y="88" width="40" height="30" rx="5"/>
<text class="mono" x="256" y="107.9" text-anchor="middle">0</text>
<text class="s m" x="256" y="134" text-anchor="middle">5</text>
<rect class="bx" x="280" y="88" width="40" height="30" rx="5"/>
<text class="mono" x="300" y="107.9" text-anchor="middle">–</text>
<text class="s m" x="300" y="134" text-anchor="middle">6</text>
<rect class="bx" x="324" y="88" width="40" height="30" rx="5"/>
<text class="mono" x="344" y="107.9" text-anchor="middle">–</text>
<text class="s m" x="344" y="134" text-anchor="middle">7</text>
<text class="m" x="372" y="108">…</text>
<path class="la" d="M394,46 V64 H256 V86" marker-end="url(#b0101fa)"/>
<rect class="bx" x="16" y="174" width="60" height="30" rx="5"/>
<text class="s m" x="46" y="193.2" text-anchor="middle">0</text>
<rect class="bxo" x="76" y="174" width="300" height="30" rx="5"/>
<text class="s mono" x="226" y="193.2" text-anchor="middle">(2847291, "lr", 0.01)</text>
<rect class="bx" x="16" y="208" width="60" height="30" rx="5"/>
<text class="s m" x="46" y="227.2" text-anchor="middle">1</text>
<rect class="bx" x="76" y="208" width="300" height="30" rx="5"/>
<text class="s mono" x="226" y="227.2" text-anchor="middle">(h₂, "epochs", 20)</text>
<path class="la" d="M266,118 V172" marker-end="url(#b0101fa)"/>
<path class="ln dash" d="M134,118 V150 H8 V223 H14" marker-end="url(#b0101fb)"/>
<text class="ok" x="390" y="194">→ 0.01</text>
<text class="s m" x="16" y="258">↑ dense entries: insertion order, no gaps</text>
<text class="s" x="16" y="282">Empty slots cost one small int, not a full entry:</text>
<text class="s ok" x="16" y="300">~25% less memory than before Python 3.6.</text>
</svg>
<figcaption>The sparse table holds only small indices; the dense array holds the real entries in insertion order.</figcaption>
</figure>

Dicts: natural choice for experiment records — fast key lookup, add/remove fields freely.

### Tuple — The Immutable, Cached, Hashable Record

`tuple` is simplest container: fixed-size `PyObject*` pointer array, allocated once, never resized. No over-allocation, no growth, no hash table. Lean C struct:

```c
// Simplified
typedef struct {
    PyObject ob_base;
    Py_ssize_t ob_size;
    PyObject *ob_item[1];    // fixed array, inline
} PyTupleObject;
```

Immutable → Python optimizes aggressively. Small tuples (length 0–1) cached and reused. `()` is singleton. Tuples of immutable elements are hashable → usable as dict keys or set elements. Useful for compound keys:

```python
# Track which hyperparameter combos you've tried
tried = set()
tried.add((0.01, 10))      # (lr, epochs) as tuple — hashable ✓
tried.add((0.001, 20))
print((0.01, 10) in tried)  # True, O(1) lookup
```

List won't work: `tried.add([0.01, 10])` → `TypeError: unhashable type: 'list'`.

Tuples use less memory than lists — no `allocated` field, no separate pointer array indirection. Elements stored inline in struct. For returning multiple values — `return loss, accuracy` — tuples are idiomatic. Python creates tuple behind scenes.

Containers: no longer black boxes. But so far data fits in memory. 50GB dataset? Can't load all at once. Need piece-by-piece, on-demand loading. Lazy iteration meets real-world ML infrastructure.

## PyTorch DataLoader — How Your Training Loop Actually Loads Data

Most use `DataLoader` with surface-level mental model: pass dataset, get batches, `num_workers > 0` = faster. Understanding internals crucial for debugging production deadlocks and bottlenecks.

Core idea: lazy iteration. 50GB dataset → load one batch at a time. Each training iteration: fetch 32 (or 64, or 128) samples, process, discard, fetch next. Memory stays O(batch\_size), not O(dataset\_size).

### The Two Contracts: Dataset and DataLoader

Two abstractions: **Dataset** defines *what* data is and how to access samples. **DataLoader** defines *how* to iterate — batching, shuffling, parallelism.

Map-style Dataset implements two methods:

```python
import torch
from torch.utils.data import Dataset, DataLoader

class ExperimentDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        features = torch.tensor([r["lr"], r["epochs"]], dtype=torch.float32)
        target = torch.tensor(r["accuracy"], dtype=torch.float32)
        return features, target
```

`__len__`: tells DataLoader sample count. `__getitem__`: fetches one sample by index. That's entire contract. DataLoader calls nothing else.

### What Happens Inside the DataLoader

`for batch in loader` — what actually happens:

```python
dataset = ExperimentDataset(results)
loader = DataLoader(dataset, batch_size=2, shuffle=True)
for features, targets in loader:
    print(features.shape, targets.shape)
    # torch.Size([2, 2]) torch.Size([2])
```

`for` loop calls `iter(loader)` → creates `_SingleProcessDataLoaderIter` (or `_MultiProcessingDataLoaderIter` if `num_workers > 0`). Iterator holds state for one pass through dataset.

```mermaid
flowchart LR
    accTitle: What Happens Inside the DataLoader
    accDescr: Flowchart: 1 Sampler Generates indices: [2, 0, 1] (shuffled) or [0, 1, 2] (sequential); 2 BatchSampler Groups into batches: [[2, 0], [1]] batch_size=2; 3 Fetch Calls dataset[2], ...
  S1["1 Sampler<br/>Generates indices:<br/>[2, 0, 1] (shuffled)<br/>or [0, 1, 2] (sequential)"] --> S2["2 BatchSampler<br/>Groups into batches:<br/>[[2, 0], [1]]<br/>batch_size=2"]
  S2 --> S3["3 Fetch<br/>Calls dataset[2], dataset[0]<br/>for each index in the batch"]
  S3 --> S4["4 Collate<br/>Stacks samples into tensors:<br/>torch.stack(samples)"]
  S4 --> R["Result: ONE batch tensor<br/>features: tensor([[0.01, 50], [0.01, 10]])<br/>targets: tensor([0.89, 0.82])"]
```

*WHAT HAPPENS WHEN YOU WRITE: `for batch in loader`. Memory: O(batch_size), not O(dataset_size). Previous batch is garbage-collected. Only one batch lives in memory at a time.*

Four stages per batch: **Sampler** generates index permutation (shuffled for training, sequential for validation). **BatchSampler** chunks into `batch_size` groups. **Fetcher** calls `dataset[idx]` for each index. **Collate** (`default_collate`) stacks samples into batched tensors.

### The num\_workers Machinery

`num_workers=0` (default): everything in main process. Fetching calls `dataset[idx]` synchronously — GPU sits idle while CPU loads/preprocesses. Common bottleneck: GPU waiting for data.

`num_workers > 0`: PyTorch spawns worker *processes* (not threads — GIL negates benefit for CPU-bound work). Each worker has own process with own dataset copy. Main process sends batch indices via `multiprocessing.Queue`, workers fetch and preprocess, send results back. Main process consumes from results queue.

```text
# What num_workers=4 looks like internally:
#
# Main process:   [send indices] → Queue → [receive batches] → GPU
#                                    ↑           ↑
# Worker 0: dataset[idx] → preprocess → result queue
# Worker 1: dataset[idx] → preprocess → result queue
# Worker 2: dataset[idx] → preprocess → result queue
# Worker 3: dataset[idx] → preprocess → result queue
#
# Workers prefetch: while GPU processes batch N,
# workers prepare batch N+1, N+2, ...
```

`prefetch_factor` (default: 2): batches each worker prepares ahead. 4 workers + prefetch\_factor=2 → up to 8 batches queued while GPU processes current. Called **double buffering** (multi-buffering). Key to hiding data loading latency behind GPU computation.

<figure class="dg">
<svg viewBox="0 0 480 322" role="img" aria-label="Timeline. With num_workers 0 the main process loads a batch, then the GPU runs it, so the GPU waits during every load. With 4 workers, each worker loads a different batch at the same time, so after a first wait the GPU runs one batch after another."><title>Timeline. With num_workers 0 the main process loads a batch, then the GPU runs it, so the GPU waits during every load. With 4 workers, each worker loads a different batch at the same time, so after a first wait the GPU runs one batch after another.</title><desc>Workers load the next batches while the GPU runs the current one, so the GPU stops waiting.</desc>
<text class="h" x="10" y="20">num_workers=0: GPU waits</text>
<text class="s" x="10" y="46">load</text>
<text class="s" x="10" y="76">GPU</text>
<rect class="bx" x="60" y="30" width="120" height="24" rx="2"/>
<text class="s" x="120" y="46.2" text-anchor="middle">load</text>
<rect class="bxw" x="60" y="60" width="120" height="24" rx="2"/>
<text class="s wa" x="120" y="76.2" text-anchor="middle">idle</text>
<rect class="bx" x="210" y="30" width="120" height="24" rx="2"/>
<text class="s" x="270" y="46.2" text-anchor="middle">load</text>
<rect class="bxw" x="210" y="60" width="120" height="24" rx="2"/>
<text class="s wa" x="270" y="76.2" text-anchor="middle">idle</text>
<rect class="bx" x="360" y="30" width="100" height="24" rx="2"/>
<text class="s" x="410" y="46.2" text-anchor="middle">load</text>
<rect class="bxw" x="360" y="60" width="100" height="24" rx="2"/>
<text class="s wa" x="410" y="76.2" text-anchor="middle">idle</text>
<rect class="bxa" x="180" y="60" width="30" height="24" rx="2"/>
<text class="s" x="195" y="76.2" text-anchor="middle">0</text>
<rect class="bxa" x="330" y="60" width="30" height="24" rx="2"/>
<text class="s" x="345" y="76.2" text-anchor="middle">1</text>
<text class="h" x="10" y="120">num_workers=4: workers load ahead</text>
<text class="s" x="10" y="148">W0</text>
<rect class="bx" x="60" y="132" width="120" height="22" rx="2"/>
<text class="s" x="120" y="147.2" text-anchor="middle">batch 0</text>
<rect class="bx" x="180" y="132" width="120" height="22" rx="2"/>
<text class="s" x="240" y="147.2" text-anchor="middle">batch 4</text>
<rect class="bx" x="300" y="132" width="120" height="22" rx="2"/>
<text class="s" x="360" y="147.2" text-anchor="middle">batch 8</text>
<text class="s" x="10" y="176">W1</text>
<rect class="bx" x="60" y="160" width="120" height="22" rx="2"/>
<text class="s" x="120" y="175.2" text-anchor="middle">batch 1</text>
<rect class="bx" x="180" y="160" width="120" height="22" rx="2"/>
<text class="s" x="240" y="175.2" text-anchor="middle">batch 5</text>
<rect class="bx" x="300" y="160" width="120" height="22" rx="2"/>
<text class="s" x="360" y="175.2" text-anchor="middle">batch 9</text>
<text class="s" x="10" y="204">W2</text>
<rect class="bx" x="60" y="188" width="120" height="22" rx="2"/>
<text class="s" x="120" y="203.2" text-anchor="middle">batch 2</text>
<rect class="bx" x="180" y="188" width="120" height="22" rx="2"/>
<text class="s" x="240" y="203.2" text-anchor="middle">batch 6</text>
<rect class="bx" x="300" y="188" width="120" height="22" rx="2"/>
<text class="s" x="360" y="203.2" text-anchor="middle">batch 10</text>
<text class="s" x="10" y="232">W3</text>
<rect class="bx" x="60" y="216" width="120" height="22" rx="2"/>
<text class="s" x="120" y="231.2" text-anchor="middle">batch 3</text>
<rect class="bx" x="180" y="216" width="120" height="22" rx="2"/>
<text class="s" x="240" y="231.2" text-anchor="middle">batch 7</text>
<rect class="bx" x="300" y="216" width="120" height="22" rx="2"/>
<text class="s" x="360" y="231.2" text-anchor="middle">batch 11</text>
<text class="s" x="10" y="262">GPU</text>
<rect class="bxw" x="60" y="246" width="120" height="24" rx="2"/>
<text class="s wa" x="120" y="262.2" text-anchor="middle">first wait</text>
<rect class="bxa" x="180" y="246" width="30" height="24" rx="2"/>
<text class="s" x="195" y="262.2" text-anchor="middle">0</text>
<rect class="bxa" x="210" y="246" width="30" height="24" rx="2"/>
<text class="s" x="225" y="262.2" text-anchor="middle">1</text>
<rect class="bxa" x="240" y="246" width="30" height="24" rx="2"/>
<text class="s" x="255" y="262.2" text-anchor="middle">2</text>
<rect class="bxa" x="270" y="246" width="30" height="24" rx="2"/>
<text class="s" x="285" y="262.2" text-anchor="middle">3</text>
<rect class="bxa" x="300" y="246" width="30" height="24" rx="2"/>
<text class="s" x="315" y="262.2" text-anchor="middle">4</text>
<rect class="bxa" x="330" y="246" width="30" height="24" rx="2"/>
<text class="s" x="345" y="262.2" text-anchor="middle">5</text>
<rect class="bxa" x="360" y="246" width="30" height="24" rx="2"/>
<text class="s" x="375" y="262.2" text-anchor="middle">6</text>
<rect class="bxa" x="390" y="246" width="30" height="24" rx="2"/>
<text class="s" x="405" y="262.2" text-anchor="middle">7</text>
<rect class="bxa" x="420" y="246" width="30" height="24" rx="2"/>
<text class="s" x="435" y="262.2" text-anchor="middle">8</text>
<text class="s m" x="10" y="294">While the GPU runs batch N, workers make N+1, N+2, …</text>
<text class="s ok" x="10" y="314">4 workers × prefetch_factor 2 → up to 8 queued</text>
</svg>
<figcaption>Workers load the next batches while the GPU runs the current one, so the GPU stops waiting.</figcaption>
</figure>

Gotchas: each worker gets *fork*/*spawn* of main process + dataset copy. Large in-memory dataset × `num_workers` = multiplied memory. Fix: memory-mapped files or lazy loading in `__getitem__`. Random state not automatically different across workers — data augmentation with `random` / `numpy.random` needs `worker_init_fn` seeding each worker differently, or identical augmentations across workers.

```python
def worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    import numpy as np
    np.random.seed(seed + worker_id)

loader = DataLoader(dataset, batch_size=32, num_workers=4,
                    worker_init_fn=worker_init_fn)
```

`pin_memory=True` allocates batch tensors in **page-locked (pinned) memory** — faster CPU-to-GPU transfers via DMA. Almost always worth enabling on GPU, but increases host memory. Can cause OOM if batches large and many prefetched batches in flight.

DataLoader's lazy batched iteration: reason training on datasets larger than RAM is possible. Containers and iteration patterns share one untouched thing — redefining what `+`, `[]`, `len()` mean for custom objects. That mechanism has a name.

## Operator Overloading — Teaching Objects New Tricks

Every `a + b` in Python is function call. Python translates to `a.__add__(b)`. `+` isn't hardcoded to "add numbers" — calls `__add__` on left operand with right as argument. What that method does: entirely up to object.

**Operator overloading** — define what operators mean for custom types. Python uses **dunder methods** ("double underscore"). Seen some already: `__len__` for `len()`, `__getitem__` for `[]`. Full set is large; here are ones you'll encounter in ML:

| **Operation** | **Syntax** | **Dunder Method** | **ML Example** |
|---|---|---|---|
| Addition | `a + b` | `__add__` | Tensor + Tensor |
| Multiplication | `a * b` | `__mul__` | Scalar \* Tensor |
| Matrix multiply | `a @ b` | `__matmul__` | Weight @ Input |
| Indexing | `a[i]` | `__getitem__` | Dataset[idx] |
| Length | `len(a)` | `__len__` | len(dataset) |
| String repr | `repr(a)` | `__repr__` | print(tensor) |
| Call as function | `a(x)` | `__call__` | model(input) |
| Comparison | `a == b` | `__eq__` | Tensor comparison |
| Boolean | `bool(a)` | `__bool__` | if tensor: ... |

Concrete example — experiment results with comparison and arithmetic:

```python
class ExperimentResult:
    def __init__(self, lr, epochs, accuracy):
        self.lr = lr
        self.epochs = epochs
        self.accuracy = accuracy

    def __repr__(self):
        return f"Exp(lr={self.lr}, epochs={self.epochs}, acc={self.accuracy:.3f})"

    def __gt__(self, other):
        return self.accuracy > other.accuracy

    def __eq__(self, other):
        return self.accuracy == other.accuracy

    def __add__(self, other):
        # Average of two experiments
        return ExperimentResult(
            lr=(self.lr + other.lr) / 2,
            epochs=(self.epochs + other.epochs) // 2,
            accuracy=(self.accuracy + other.accuracy) / 2
        )

exp1 = ExperimentResult(0.01, 10, 0.82)
exp2 = ExperimentResult(0.001, 20, 0.91)

print(exp2 > exp1)      # True — __gt__ compares accuracy
print(sorted([exp1, exp2]))  # [Exp(lr=0.01, epochs=10, acc=0.820), ...]
print(exp1 + exp2)       # Exp(lr=0.006, epochs=15, acc=0.865)
```

`sorted()` works on custom objects because we defined `__gt__`. Python sort needs only pair comparison — dunders provide that interface.

### The \_\_call\_\_ Method — Why model(x) Works

Most important dunder in PyTorch. `output = model(input)` → `model.__call__(input)`. In `nn.Module`, `__call__` runs hooks, handles autograd setup, manages train/eval mode, *then* calls `forward`. Never call `model.forward(input)` directly — skips all that machinery.

```python
import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)

model = SimpleModel(2, 1)
x = torch.tensor([[0.01, 10.0]])
output = model(x)      # calls model.__call__(x) → runs hooks → calls forward(x)
print(output)           # tensor([[...]], grad_fn=<AddmmBackward0>)
```

`__matmul__` (`@`) added in Python 3.5 for scientific computing. Before: `np.dot(A, B)` or `A.dot(B)` — unreadable in chains. Now: `output = W @ x + b`. Linear layer in one line.

### The Reverse Operators

Subtlety: `2 * tensor` → first tries `int.__mul__(2, tensor)`. Integer can't multiply tensor → returns `NotImplemented`. Python tries **reflected** operator: `tensor.__rmul__(2)`. PyTorch defines `__rmul__` → works. Without this: always write `tensor * 2`, never `2 * tensor`.

```python
x = torch.tensor([1.0, 2.0, 3.0])
print(2 * x)    # tensor([2., 4., 6.]) — int.__mul__ fails → tensor.__rmul__ succeeds
print(x * 2)    # tensor([2., 4., 6.]) — tensor.__mul__ succeeds directly
```

Operator overloading makes PyTorch feel like math. `loss = (predictions - targets) ** 2` works because tensors define `__sub__` and `__pow__`. Every operator: method call that builds computation graph for autograd. Dunders all the way down.

Objects define own behavior for built-in operations. Passed around, stored, combined. Most fundamental unit: function. In Python, functions are objects.

## Functions Are Objects

In Python, function is object — instance of `function` type, heap-allocated `PyObject`. Has attributes (`__name__`, `__doc__`, `__defaults__`). Assign to variable, put in list, pass as argument, return from function.

Property: **first-class citizen**. Foundation of closures, higher-order functions, callbacks.

```python
def square(x):
    return x * x

def apply(func, value):
    return func(value)

print(apply(square, 5))   # 25 — we passed a function as an argument
```

Used this in `sorted(results, key=lambda r: r["accuracy"])`. `key` accepts function. `lambda` — anonymous function expression — passed as sorting criterion. `sorted` calls it on each element.

`lambda` = shorthand for single-expression function. `lambda r: r["accuracy"]` exactly equivalent to:

```python
def get_accuracy(r):
    return r["accuracy"]
```

Only difference: `lambda` doesn't bind name. Creates function object, hands it over unnamed. Use `lambda` for short throwaway functions. Use `def` for anything more — readability over cleverness.

Functions-as-objects is useful alone. Real power: function *remembers* variables from creation scope. That's a closure.

## Closures — Captured State

**Closure**: function that remembers enclosing scope variables even after that scope finishes. "Closes over" those variables, carries them wherever it goes.

```python
def make_threshold_filter(min_accuracy):
    def passes(result):
        return result["accuracy"] >= min_accuracy
    return passes

is_good = make_threshold_filter(0.85)
print(is_good(results[0]))  # False (0.82 < 0.85)
print(is_good(results[1]))  # True (0.91 >= 0.85)
```

`make_threshold_filter(0.85)` called → creates inner `passes` and returns it. Outer function finished — local scope gone. `passes` still accesses `min_accuracy` because Python stores it in **cell object** attached to function. Inner function carries environment.

Gotcha: closures capture *variable*, not *value*. Called **late binding**:

```python
filters = []
for threshold in [0.7, 0.8, 0.9]:
    filters.append(lambda r: r["accuracy"] >= threshold)

# You'd expect three different filters. But:
print(filters[0]({"accuracy": 0.75}))  # False — threshold is 0.9, not 0.7!
```

All three lambdas close over *same variable* `threshold`, not value at each iteration. By call time: `threshold` = final loop value 0.9. Fix: capture current value as default argument:

```python
filters = []
for threshold in [0.7, 0.8, 0.9]:
    filters.append(lambda r, t=threshold: r["accuracy"] >= t)
    # t=threshold evaluates at definition time, freezing the value
```

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Left: three lambdas all point to one variable threshold, which ends the loop at 0.9, so f0 with accuracy 0.75 gives False. Right: each lambda keeps its own default t, 0.7, 0.8 and 0.9, so f0 gives True."><title>Left: three lambdas all point to one variable threshold, which ends the loop at 0.9, so f0 with accuracy 0.75 gives False. Right: each lambda keeps its own default t, 0.7, 0.8 and 0.9, so f0 gives True.</title><desc>Late binding shares one variable; a default argument freezes the value at definition time.</desc>
<defs><marker id="b0101ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Late binding</text>
<text class="h" x="256" y="22">t=threshold default</text>
<line class="gr" x1="240" y1="8" x2="240" y2="238"/>
<rect class="bx" x="20" y="40" width="56" height="28" rx="5"/>
<text class="mono" x="48" y="58.9" text-anchor="middle">f0</text>
<path class="ln" d="M76,54 L134,84" marker-end="url(#b0101ha)"/>
<rect class="bx" x="20" y="80" width="56" height="28" rx="5"/>
<text class="mono" x="48" y="98.9" text-anchor="middle">f1</text>
<path class="ln" d="M76,94 L134,94" marker-end="url(#b0101ha)"/>
<rect class="bx" x="20" y="120" width="56" height="28" rx="5"/>
<text class="mono" x="48" y="138.9" text-anchor="middle">f2</text>
<path class="ln" d="M76,134 L134,104" marker-end="url(#b0101ha)"/>
<rect class="bxw" x="136" y="70" width="92" height="48" rx="5"/>
<text class="s mono" x="182" y="90.2" text-anchor="middle">threshold</text>
<text class="s mono" x="182" y="106.2" text-anchor="middle">= 0.9</text>
<text class="s m" x="182" y="134" text-anchor="middle">loop ended</text>
<rect class="bxo" x="262" y="40" width="150" height="28" rx="5"/>
<text class="s mono" x="337" y="58.2" text-anchor="middle">f0: t = 0.7</text>
<rect class="bxo" x="262" y="80" width="150" height="28" rx="5"/>
<text class="s mono" x="337" y="98.2" text-anchor="middle">f1: t = 0.8</text>
<rect class="bxo" x="262" y="120" width="150" height="28" rx="5"/>
<text class="s mono" x="337" y="138.2" text-anchor="middle">f2: t = 0.9</text>
<line class="gr" x1="16" y1="160" x2="230" y2="160"/>
<line class="gr" x1="256" y1="160" x2="470" y2="160"/>
<text class="s mono" x="20" y="184">f0({"accuracy": 0.75})</text>
<text class="s mono" x="20" y="206">0.75 &gt;= 0.9</text>
<text class="wa" x="20" y="228">False</text>
<text class="s mono" x="262" y="184">f0({"accuracy": 0.75})</text>
<text class="s mono" x="262" y="206">0.75 &gt;= 0.7</text>
<text class="ok" x="262" y="228">True</text>
</svg>
<figcaption>Late binding shares one variable; a default argument freezes the value at definition time.</figcaption>
</figure>

Default arguments evaluated at definition time — same behavior that caused mutable default bug *fixes* late binding here. Same rule, opposite consequence. Python is consistent. Mental models are not.

Closures power many ML patterns: LR schedulers closing over optimizer, callbacks closing over training state. And context managers. Speaking of which — "set up, do work, tear down" pattern appears constantly in PyTorch training loops.

## Context Managers — PyTorch's Train, Eval, and No-Grad

PyTorch training loop rhythm: train epoch, evaluate on validation, repeat. Switching train→eval requires state changes that *must* happen and *must be undone*. Getting wrong: insidious bugs — validation accuracy looks fine but model still in training mode with dropout active, or gradients silently computed eating GPU memory during inference.

Python's `with` statement and **context manager** protocol: set up, do work, guarantee teardown even if crash. Three most important context managers in PyTorch — here's how they work.

### torch.no\_grad() — The Memory Saver

During training, PyTorch builds **computation graph** — every tensor operation recorded so `.backward()` can compute gradients. Graph consumes memory. During inference: no gradients needed. Forward pass should run without recording.

```python
model = SimpleModel(2, 1)
x = torch.tensor([[0.01, 10.0]])

# WITHOUT no_grad — computation graph is built (wasteful during inference)
output = model(x)
print(output.requires_grad)  # True — graph was recorded, memory allocated

# WITH no_grad — no graph, no gradient memory
with torch.no_grad():
    output = model(x)
    print(output.requires_grad)  # False — clean, no graph overhead
```

`torch.no_grad()` internals: entering `with` block sets thread-local flag → autograd engine stops recording. Every tensor op inside skips graph construction. Exit — normal or exception — restores flag. Guarantee: if inference code throws, no-grad flag doesn't stay stuck for rest of program.

### model.train() and model.eval() — Behavioral Switches

Some layers behave differently in train vs inference. **Dropout**: randomly zeros neurons during training, passes everything during inference. **BatchNorm**: batch stats during training, running-average stats during inference. Layers check model's `training` flag.

```python
model.train()   # sets self.training = True on model and ALL submodules
# Dropout is active, BatchNorm uses batch stats

model.eval()    # sets self.training = False on model and ALL submodules
# Dropout is disabled, BatchNorm uses running stats
```

Common mistake: `model.eval()` without `torch.no_grad()`. Different things. `model.eval()`: changes layer behavior (dropout, batchnorm). `torch.no_grad()`: disables gradient computation. Almost always want both during validation:

```python
def validate(model, val_loader, criterion):
    model.eval()                          # change layer behavior
    total_loss = 0.0
    with torch.no_grad():                 # stop recording gradients
        for features, targets in val_loader:
            output = model(features)
            loss = criterion(output, targets)
            total_loss += loss.item()
    model.train()                         # restore training behavior
    return total_loss / len(val_loader)
```

Must remember `model.train()` at end. Forget — or exception interrupts — model stays in eval mode. Dropout won't fire, BatchNorm uses stale running stats, training silently degrades.

### How Context Managers Work Under the Hood

Context manager: any object implementing `__enter__` and `__exit__`. `with obj as x` → calls `x = obj.__enter__()`. Block ends (normal or exception) → `obj.__exit__(exc_type, exc_val, exc_tb)`.

`torch.no_grad()` simplified:

```python
# Simplified from torch/autograd/grad_mode.py
class no_grad:
    def __enter__(self):
        self.prev = torch.is_grad_enabled()   # save previous state
        torch.set_grad_enabled(False)          # disable gradients
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        torch.set_grad_enabled(self.prev)      # restore previous state
        return False                           # don't suppress exceptions
```

`__exit__` restores grad state regardless of how block ended. Safety guarantee: inference code raises error → gradients still re-enabled.

Build own context managers for ML patterns. Here's one handling train/eval switching:

```python
from contextlib import contextmanager

@contextmanager
def eval_mode(model):
    """Context manager that handles model.eval() + no_grad safely."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield model
    finally:
        if was_training:
            model.train()

# Now validation is safe even if something crashes:
with eval_mode(model) as m:
    for batch in val_loader:
        output = m(batch)
        # ... if an exception occurs here, model.train() is still called
```

`@contextmanager` from `contextlib` turns generator function into context manager. Code before `yield` = `__enter__`, code after `yield` in `finally` = `__exit__`. Closures, dunder methods, generators — all working together.

Another production context manager: `torch.cuda.amp.autocast()` for mixed-precision training. Temporarily changes default dtype to `float16` or `bfloat16` → faster computation on modern GPUs:

```python
from torch.amp import autocast, GradScaler

# Assumes model, optimizer, criterion, and train_loader are already defined
scaler = GradScaler()

for features, targets in train_loader:
    optimizer.zero_grad()

    with autocast(device_type='cuda'):         # forward pass in float16/bfloat16
        output = model(features)
        loss = criterion(output, targets)

    scaler.scale(loss).backward()              # backward in float32
    scaler.step(optimizer)
    scaler.update()
```

Pattern always same: set up temporary state, yield control, guarantee cleanup. Most reliable way to manage complex state transitions in ML training.

## Recall
1. Why does `len("café")` give 4 but `len("café".encode("utf-8"))` give 5?
2. Why is `float16` risky for training, and what does `bfloat16` trade to avoid that risk?
3. What happens in memory when you write `b = a` for a list?
4. Why is `x in my_set` O(1) on average while `x in my_list` is O(n)?
5. What are the four stages the DataLoader runs for each batch?
6. Why do lambdas made in a loop all see the last loop value, and how do you fix it?
7. Why do you need both `model.eval()` and `torch.no_grad()` during validation?

<details><summary>Answers</summary>

1. `str` counts code points (4), but UTF-8 stores `é` as 2 bytes, so the bytes object has 5 bytes.
2. `float16` overflows at 65,504; a gradient spike gives `inf`, then `NaN`. `bfloat16` keeps the `float32` exponent range (no overflow) but has fewer mantissa bits (less precision).
3. No copy is made. Name `b` points to the same `PyListObject` as `a`, and the list's `ob_refcnt` goes from 1 to 2.
4. A set is a hash table: compute `hash(x) % num_slots`, jump to the slot, check equality. A list must walk every pointer and call `__eq__` on each element.
5. Sampler (generates indices), BatchSampler (groups them into `batch_size` chunks), Fetch (calls `dataset[idx]`), Collate (stacks samples into batch tensors).
6. Closures capture the variable, not the value (late binding). Capture the current value as a default argument: `lambda r, t=threshold: ...`.
7. `model.eval()` changes layer behavior (dropout off, BatchNorm uses running stats). `torch.no_grad()` stops gradient recording. They do different things.

</details>

## Related on BackpropBytes
- [Text: UTF-8 and str vs bytes](../learn/04-text-utf-8-and-str-vs-bytes.html)
- [What an object is](../learn/05-what-an-object-is.html)
- [Containers from the inside](../learn/06-containers-from-the-inside.html)
- [Scope and closures](../learn/08-scope-and-closures.html)
- [Context managers](../learn/10-context-managers.html)
- [087 — PyTorch DataLoader — How Your Training Loop Actually Loads Data](../topics/087-pytorch-dataloader-how-your-training-loop-actually-loads-data.html)
