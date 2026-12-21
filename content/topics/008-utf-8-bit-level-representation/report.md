# 008 — UTF-8 Bit-Level Representation

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

UTF-8 encodes 1–4 code units per code point, using a prefix structure. The first byte has a leader bit pattern: `0`, `110`, `1110`, `11110`. Continuation bytes always start with `10`. This is self-synchronizing: you can find character boundaries from any pos.

---

## Deep reads

### Source 1: RFC 3629 — UTF-8
**URL:** https://www.rfc-editor.org/rfc/rfc3629.html

- The authoritative definition of UTF-8.
- UTF-8 encodes 1–4 octets per character.
- `0xxxxxxx` for 1-byte (ASCII 0–127).
- `110xxxxx 10xxxxxx` for 2-byte (U+0080–U+07FF).
- `1110xxxx 10xxxxxx 10xxxxxx` for 3-byte (U+0800–U+FFFF).
- `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` for 4-byte (U+10000–U+10FFFF).
- The bits of the character number are distributed from the lowest-order to the highest-order octet.
- A UTF-8 string is a sequence of UTF8-char. Croatian ABNF syntax is recursive.
- Overlong sequences are an error (security risk: `C0 80` → `U+0000`).
- [checked]

### Source 2: RFC 3629 — Encoding Algorithm
**URL:** https://www.rfc-editor.org/rfc/rfc3629.html#section-4

- Encoding: determine the number of octets from the character number. Prepare the high-order bits. Fill in bits from the character number (start from the lowest-order bit of the last octet).
- Decoding: initialize a binary number with all bits set to 0. Determine which bits encode the character number from the number of octets. Distribute bits from the sequence to the binary number, first the lower-order bits from the last octet and proceeding to the left.
- Implementations MUST protect against decoding invalid sequences (overlong, surrogate).
- [checked]

### Source 3: UTF-8 — Wikipedia
**URL:** https://en.wikipedia.org/wiki/UTF-8

- UTF-8 supports all 1,112,064 valid Unicode code points using a variable-width encoding.
- As of 2026, ~99.1% of webpages are transmitted as UTF-8.
- UTF-8 is a prefix code: no byte sequence can be confused for another.
- Self-synchronizing: back up at most 3 bytes to find the start of a code point.
- The first 128 code points (ASCII) need one byte. The next 1,920 code points need two bytes.
- Three bytes for the remaining 61,440 codepoints of the BMP. Four bytes for the 1,048,576 non-BMP code points.
- Overlong encodings: encoding a code point with more bytes than necessary. A security problem (IIS, Tomcat vulnerabilities).
- [checked]

### Source 4: The Bytes/Character Stream — Real Python
**URL:** https://realpython.com/python-encodings-guide/

- `" ".join(f"{i:08b}" for i in (0xc3, 0xb1))` → `11000011 10110001`.
- Two bytes: `0xc3 0xb1` = the character `ñ` (code point U+00F1, 11 bits).
- UTF-8 is a prefix code: `110xxxxx` means "2-byte sequence, leading". `10xxxxxx` means "continuation".
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 228" role="img" aria-label="U+00F1 is 11 bits 00011110001. The first 5 bits go after the lead prefix 110, giving 11000011 = C3. The last 6 bits go after the continuation prefix 10, giving 10110001 = B1."><title>U+00F1 is 11 bits 00011110001. The first 5 bits go after the lead prefix 110, giving 11000011 = C3. The last 6 bits go after the continuation prefix 10, giving 10110001 = B1.</title><desc>The 11 code-point bits are split 5 + 6 and dropped into the free slots after the prefixes 110 and 10.</desc>
<text class="h" x="20" y="22">ñ = U+00F1 → 2 bytes</text>
<text class="s m" x="20" y="44">11 bits of the code point</text>
<rect class="bxa" x="108" y="52" width="24" height="28"/><text class="mono" x="120" y="71" text-anchor="middle">0</text><rect class="bxa" x="132" y="52" width="24" height="28"/><text class="mono" x="144" y="71" text-anchor="middle">0</text><rect class="bxa" x="156" y="52" width="24" height="28"/><text class="mono" x="168" y="71" text-anchor="middle">0</text><rect class="bxa" x="180" y="52" width="24" height="28"/><text class="mono" x="192" y="71" text-anchor="middle">1</text><rect class="bxa" x="204" y="52" width="24" height="28"/><text class="mono" x="216" y="71" text-anchor="middle">1</text><rect class="bxo" x="228" y="52" width="24" height="28"/><text class="mono" x="240" y="71" text-anchor="middle">1</text><rect class="bxo" x="252" y="52" width="24" height="28"/><text class="mono" x="264" y="71" text-anchor="middle">1</text><rect class="bxo" x="276" y="52" width="24" height="28"/><text class="mono" x="288" y="71" text-anchor="middle">0</text><rect class="bxo" x="300" y="52" width="24" height="28"/><text class="mono" x="312" y="71" text-anchor="middle">0</text><rect class="bxo" x="324" y="52" width="24" height="28"/><text class="mono" x="336" y="71" text-anchor="middle">0</text><rect class="bxo" x="348" y="52" width="24" height="28"/><text class="mono" x="360" y="71" text-anchor="middle">1</text><rect class="bx" x="40" y="142" width="24" height="28"/><text class="mono m" x="52" y="161" text-anchor="middle">1</text><rect class="bx" x="64" y="142" width="24" height="28"/><text class="mono m" x="76" y="161" text-anchor="middle">1</text><rect class="bx" x="88" y="142" width="24" height="28"/><text class="mono m" x="100" y="161" text-anchor="middle">0</text><rect class="bxa" x="112" y="142" width="24" height="28"/><text class="mono" x="124" y="161" text-anchor="middle">0</text><rect class="bxa" x="136" y="142" width="24" height="28"/><text class="mono" x="148" y="161" text-anchor="middle">0</text><rect class="bxa" x="160" y="142" width="24" height="28"/><text class="mono" x="172" y="161" text-anchor="middle">0</text><rect class="bxa" x="184" y="142" width="24" height="28"/><text class="mono" x="196" y="161" text-anchor="middle">1</text><rect class="bxa" x="208" y="142" width="24" height="28"/><text class="mono" x="220" y="161" text-anchor="middle">1</text><rect class="bx" x="248" y="142" width="24" height="28"/><text class="mono m" x="260" y="161" text-anchor="middle">1</text><rect class="bx" x="272" y="142" width="24" height="28"/><text class="mono m" x="284" y="161" text-anchor="middle">0</text><rect class="bxo" x="296" y="142" width="24" height="28"/><text class="mono" x="308" y="161" text-anchor="middle">1</text><rect class="bxo" x="320" y="142" width="24" height="28"/><text class="mono" x="332" y="161" text-anchor="middle">1</text><rect class="bxo" x="344" y="142" width="24" height="28"/><text class="mono" x="356" y="161" text-anchor="middle">0</text><rect class="bxo" x="368" y="142" width="24" height="28"/><text class="mono" x="380" y="161" text-anchor="middle">0</text><rect class="bxo" x="392" y="142" width="24" height="28"/><text class="mono" x="404" y="161" text-anchor="middle">0</text><rect class="bxo" x="416" y="142" width="24" height="28"/><text class="mono" x="428" y="161" text-anchor="middle">1</text>
<path class="la dash" d="M108,82 L112,140 M228,82 L232,140"/>
<path class="lo dash" d="M228,82 L296,140 M372,82 L440,140"/>
<text class="l mono" x="136" y="194" text-anchor="middle">C3</text>
<text class="l mono" x="344" y="194" text-anchor="middle">B1</text>
<text class="s m" x="136" y="216" text-anchor="middle">110 = 2-byte lead</text>
<text class="s m" x="344" y="216" text-anchor="middle">10 = continuation</text>
</svg>
<figcaption>The 11 code-point bits are split 5 + 6 and dropped into the free slots after the prefixes 110 and 10.</figcaption>
</figure>

---

## The Prefix Table

| Byte 1 | Byte 2 | Byte 3 | Byte 4 | Range |
|---|---|---|---|---|
| `0xxxxxxx` | | | | U+0000–U+007F (ASCII) |
| `110xxxxx` | `10xxxxxx` | | | U+0080–U+07FF |
| `1110xxxx` | `10xxxxxx` | `10xxxxxx` | | U+0800–U+FFFF |
| `11110xxx` | `10xxxxxx` | `10xxxxxx` | `10xxxxxx` | U+10000–U+10FFFF |

## The Encoding Algorithm

1. Determine the number of octets from the character number.
2. Prepare the high-order bits as the leader/continuation pattern.
3. Fill in bits from the character number (lowest bit first, last octet first).
4. Check: no overlong sequence, no surrogate, no > U+10FFFF.

## The Decoding Algorithm

1. Read the first byte. Count the leading 1s to get the number of octets (`N`).
2. Initialize a binary number with all bits 0.
3. Distribute the `x` bits from each octet: first octet's first `N` bits, then each continuation byte's 6 bits.
4. The result is the character number (code point).
5. Protect against overlong sequences and surrogates.

## The Self-Synchronizing Property

UTF-8 is self-synchronizing: from ANY position, back up at most 3 bytes to find the start of a code point.

- `0xxxxxxx` → start (1-byte)
- `110xxxxx` → start (2-byte)
- `1110xxxx` → start (3-byte)
- `11110xxx` → start (4-byte)
- `10xxxxxx` → continuation

This means: a dropped byte on a network can be skipped, and the stream continues.

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="Bytes of a, ñ, U+1F600: 61 C3 B1 F0 9F 98 80. Landing at position 5 (98, a continuation byte), the reader backs up over 9F to F0 at position 3, a lead byte, which is the start."><title>Bytes of a, ñ, U+1F600: 61 C3 B1 F0 9F 98 80. Landing at position 5 (98, a continuation byte), the reader backs up over 9F to F0 at position 3, a lead byte, which is the start.</title><desc>Continuation bytes all start with 10, so from any byte you step back (at most 3 times) until you hit a lead byte.</desc>
<defs><marker id="d012a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Land mid-character, back up</text>
<text class="s ac" x="352" y="42" text-anchor="middle">land here</text>
<path class="la" d="M352,46 V66" marker-end="url(#d012a)"/>
<path class="la" d="M338,70 Q324,52 310,68" marker-end="url(#d012a)"/>
<path class="la" d="M282,70 Q268,52 254,68" marker-end="url(#d012a)"/>
<rect class="bx" x="44" y="70" width="56" height="40"/><text class="s m" x="72" y="84" text-anchor="middle">0</text><text class="mono" x="72" y="102" text-anchor="middle">61</text><text class="s m" x="72" y="128" text-anchor="middle">0…</text><rect class="bx" x="100" y="70" width="56" height="40"/><text class="s m" x="128" y="84" text-anchor="middle">1</text><text class="mono" x="128" y="102" text-anchor="middle">C3</text><text class="s m" x="128" y="128" text-anchor="middle">110…</text><rect class="bx" x="156" y="70" width="56" height="40"/><text class="s m" x="184" y="84" text-anchor="middle">2</text><text class="mono" x="184" y="102" text-anchor="middle">B1</text><text class="s m" x="184" y="128" text-anchor="middle">10…</text><rect class="bxo" x="212" y="70" width="56" height="40"/><text class="s m" x="240" y="84" text-anchor="middle">3</text><text class="mono" x="240" y="102" text-anchor="middle">F0</text><text class="s ok" x="240" y="128" text-anchor="middle">11110…</text><rect class="bx" x="268" y="70" width="56" height="40"/><text class="s m" x="296" y="84" text-anchor="middle">4</text><text class="mono" x="296" y="102" text-anchor="middle">9F</text><text class="s m" x="296" y="128" text-anchor="middle">10…</text><rect class="bxa" x="324" y="70" width="56" height="40"/><text class="s m" x="352" y="84" text-anchor="middle">5</text><text class="mono" x="352" y="102" text-anchor="middle">98</text><text class="s ac" x="352" y="128" text-anchor="middle">10…</text><rect class="bx" x="380" y="70" width="56" height="40"/><text class="s m" x="408" y="84" text-anchor="middle">6</text><text class="mono" x="408" y="102" text-anchor="middle">80</text><text class="s m" x="408" y="128" text-anchor="middle">10…</text><path class="ln" d="M48,138 V144 H96 V138"/><text class="s" x="72.0" y="160" text-anchor="middle">a</text><path class="ln" d="M104,138 V144 H208 V138"/><text class="s" x="156.0" y="160" text-anchor="middle">ñ</text><path class="ln" d="M216,138 V144 H432 V138"/><text class="s" x="324.0" y="160" text-anchor="middle">U+1F600</text>
<text class="s ok" x="20" y="186">F0 starts with 11110: start found after 2 steps back</text>
</svg>
<figcaption>Continuation bytes all start with 10, so from any byte you step back (at most 3 times) until you hit a lead byte.</figcaption>
</figure>

## The Memory Math

- 1 ASCII char = 1 byte. `len("abc")` → 3 for str, 3 for bytes.
- `len("é")` → 1 for str, 2 for bytes (110, 10110001).
- `len("😀")` → 1 for str, 4 for bytes (11110, 10000001, 10000000, 10000000).
- Sorting UTF-8 bytes = sorting UTF-16 code points (in most cases).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="U+1F600 as 21 bits splits into groups 000, 011111, 011000, 000000. With prefixes 11110 and 10 they become F0 9F 98 80."><title>U+1F600 as 21 bits splits into groups 000, 011111, 011000, 000000. With prefixes 11110 and 10 they become F0 9F 98 80.</title><desc>The 21 bits of U+1F600 go 3 + 6 + 6 + 6 into one lead byte and three continuation bytes.</desc>
<text class="h" x="20" y="22">U+1F600 → 4 bytes</text>
<text class="mono" x="20" y="48">21 bits:</text><text class="mono ac" x="104" y="48">000 011111 011000 000000</text>
<text class="s m" x="20" y="87">byte 1</text><rect class="bx" x="86" y="68" width="24" height="28"/><text class="mono m" x="98" y="87" text-anchor="middle">1</text><rect class="bx" x="110" y="68" width="24" height="28"/><text class="mono m" x="122" y="87" text-anchor="middle">1</text><rect class="bx" x="134" y="68" width="24" height="28"/><text class="mono m" x="146" y="87" text-anchor="middle">1</text><rect class="bx" x="158" y="68" width="24" height="28"/><text class="mono m" x="170" y="87" text-anchor="middle">1</text><rect class="bx" x="182" y="68" width="24" height="28"/><text class="mono m" x="194" y="87" text-anchor="middle">0</text><rect class="bxa" x="206" y="68" width="24" height="28"/><text class="mono" x="218" y="87" text-anchor="middle">0</text><rect class="bxa" x="230" y="68" width="24" height="28"/><text class="mono" x="242" y="87" text-anchor="middle">0</text><rect class="bxa" x="254" y="68" width="24" height="28"/><text class="mono" x="266" y="87" text-anchor="middle">0</text><text class="l mono" x="304" y="89" text-anchor="middle">F0</text><text class="s m" x="340" y="87">lead: 11110</text><text class="s m" x="20" y="127">byte 2</text><rect class="bx" x="86" y="108" width="24" height="28"/><text class="mono m" x="98" y="127" text-anchor="middle">1</text><rect class="bx" x="110" y="108" width="24" height="28"/><text class="mono m" x="122" y="127" text-anchor="middle">0</text><rect class="bxa" x="134" y="108" width="24" height="28"/><text class="mono" x="146" y="127" text-anchor="middle">0</text><rect class="bxa" x="158" y="108" width="24" height="28"/><text class="mono" x="170" y="127" text-anchor="middle">1</text><rect class="bxa" x="182" y="108" width="24" height="28"/><text class="mono" x="194" y="127" text-anchor="middle">1</text><rect class="bxa" x="206" y="108" width="24" height="28"/><text class="mono" x="218" y="127" text-anchor="middle">1</text><rect class="bxa" x="230" y="108" width="24" height="28"/><text class="mono" x="242" y="127" text-anchor="middle">1</text><rect class="bxa" x="254" y="108" width="24" height="28"/><text class="mono" x="266" y="127" text-anchor="middle">1</text><text class="l mono" x="304" y="129" text-anchor="middle">9F</text><text class="s m" x="340" y="127">cont: 10</text><text class="s m" x="20" y="167">byte 3</text><rect class="bx" x="86" y="148" width="24" height="28"/><text class="mono m" x="98" y="167" text-anchor="middle">1</text><rect class="bx" x="110" y="148" width="24" height="28"/><text class="mono m" x="122" y="167" text-anchor="middle">0</text><rect class="bxa" x="134" y="148" width="24" height="28"/><text class="mono" x="146" y="167" text-anchor="middle">0</text><rect class="bxa" x="158" y="148" width="24" height="28"/><text class="mono" x="170" y="167" text-anchor="middle">1</text><rect class="bxa" x="182" y="148" width="24" height="28"/><text class="mono" x="194" y="167" text-anchor="middle">1</text><rect class="bxa" x="206" y="148" width="24" height="28"/><text class="mono" x="218" y="167" text-anchor="middle">0</text><rect class="bxa" x="230" y="148" width="24" height="28"/><text class="mono" x="242" y="167" text-anchor="middle">0</text><rect class="bxa" x="254" y="148" width="24" height="28"/><text class="mono" x="266" y="167" text-anchor="middle">0</text><text class="l mono" x="304" y="169" text-anchor="middle">98</text><text class="s m" x="340" y="167">cont: 10</text><text class="s m" x="20" y="207">byte 4</text><rect class="bx" x="86" y="188" width="24" height="28"/><text class="mono m" x="98" y="207" text-anchor="middle">1</text><rect class="bx" x="110" y="188" width="24" height="28"/><text class="mono m" x="122" y="207" text-anchor="middle">0</text><rect class="bxa" x="134" y="188" width="24" height="28"/><text class="mono" x="146" y="207" text-anchor="middle">0</text><rect class="bxa" x="158" y="188" width="24" height="28"/><text class="mono" x="170" y="207" text-anchor="middle">0</text><rect class="bxa" x="182" y="188" width="24" height="28"/><text class="mono" x="194" y="207" text-anchor="middle">0</text><rect class="bxa" x="206" y="188" width="24" height="28"/><text class="mono" x="218" y="207" text-anchor="middle">0</text><rect class="bxa" x="230" y="188" width="24" height="28"/><text class="mono" x="242" y="207" text-anchor="middle">0</text><rect class="bxa" x="254" y="188" width="24" height="28"/><text class="mono" x="266" y="207" text-anchor="middle">0</text><text class="l mono" x="304" y="209" text-anchor="middle">80</text><text class="s m" x="340" y="207">cont: 10</text>
<text class="ok" x="20" y="240">bytes: F0 9F 98 80</text>
</svg>
<figcaption>The 21 bits of U+1F600 go 3 + 6 + 6 + 6 into one lead byte and three continuation bytes.</figcaption>
</figure>

## Next targets

- 009: BOM and byte-order marks (the endianness problem)
- 010: Surrogates and UTF-16 (astral chars)

---

<!-- Continue appending research findings as we go -->
