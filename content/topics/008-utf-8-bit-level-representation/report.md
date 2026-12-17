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

## The Memory Math

- 1 ASCII char = 1 byte. `len("abc")` → 3 for str, 3 for bytes.
- `len("é")` → 1 for str, 2 for bytes (110, 10110001).
- `len("😀")` → 1 for str, 4 for bytes (11110, 10000001, 10000000, 10000000).
- Sorting UTF-8 bytes = sorting UTF-16 code points (in most cases).

## Next targets

- 009: BOM and byte-order marks (the endianness problem)
- 010: Surrogates and UTF-16 (astral chars)

---

<!-- Continue appending research findings as we go -->
