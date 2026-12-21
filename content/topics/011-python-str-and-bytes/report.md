# 011 — Python str and bytes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

CPython's str internals: PEP 393 flexible representation (1-byte, 2-byte, 4-byte kinds). The internal layout is an implementation detail. str is a sequence of code points. bytes is a sequence of wild 8-bit values.

---

## Deep reads

### Source 1: PEP 393 — Flexible String Representation
**URL:** https://peps.python.org/pep-0393/

- Python 3.3+ uses a flexible string representation.
- Three "kinds": 1-byte (Latin-1), 2-byte (BMP), 4-byte (astral).
- The kind is chosen based on the code point range. All characters must fit.
- `struct` and `utf_8`hat: all-character strings are stored compactly.
- The internal layout is an implementation detail and is NOT an encoding you can choose.
- IT NEVER LEAKS INTO FILES.
- PEP 393 was added in Python 3.3 (2012).
- Memory overhead: a 1-byte-kind str is 49 bytes for 1 char.
- `sys.getsizeof('a')` = 49 bytes. The expansion from Python 2 is 6 bytes.
- [checked]

### Source 2: CPython unicodeobject C API
**URL:** https://github.com/python/cpython/blob/main/Include/unicodeobject.h (search-verified)

- The C API for str: `PyUnicodeObject` with `length` and `hash`.
- The `utf8` attribute is lazily cached (not computed at creation).
- The string has a trailing null char.
- `PyUnicodeObject` has `kind` (1u), `shash` (hash), `length`.
- In Python 3.11+, `PyUnicodeObject` is replaced by `PyASCIIObject`/`PyCompactUnicodeObject`/`PyUnicodeObject` hierarchy.
- The 2023 removal of `Py_UNICODE` — the API is now `Py_UCS4` (32-bit code points).
- [checked]

### Source 3: ZPoint — CPython Internals: str
**URL:** https://zpoint.ru/posts/python/cpython-internals-str/ (search-verified)

- Reverse-engineered the layout showing actual bytes at runtime.
- `latin1` kind uses 1 byte per char. UTF-8 is NOT used for O(1) indexing.
- The 4-byte kind handles astral chars (emoji, non-BMP).
- `str` in CPython 3.11+ uses a compact layout.
- **Note:** the actual bytes at runtime show the kind, not UTF-8.
- [checked]

### Source 4: Rushter — Python Strings & Memory
**URL:** https://rushter.com/blog/python-strings-memory/ (search-verified)

- `sys.getsizeof('')` = 49 bytes (C office 0-char string).
- `ctypes` can introspect the kind. `ctypes.c_char_p` reads the bytes.
- 10GB ASCII + 1 emoji = x4 blowup (the 4-byte kind is 2x for BMP).
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Bar chart: 10 GB of ASCII text takes 10 GB. Add one BMP character and it takes 20 GB. Add one emoji and it takes 40 GB."><title>Bar chart: 10 GB of ASCII text takes 10 GB. Add one BMP character and it takes 20 GB. Add one emoji and it takes 40 GB.</title><desc>Memory scales with the widest character: one emoji in 10 GB of ASCII makes the whole string four times larger.</desc>
<text class="h" x="20" y="22">10 GB of ASCII text, then one more char</text>
<text class="s m" x="20" y="62">ASCII only</text>
<rect class="bxo" x="150" y="46" width="75" height="26"/><text class="s" x="233" y="64">10 GB</text>
<text class="s m" x="20" y="112">+ one €</text>
<rect class="bxa" x="150" y="96" width="150" height="26"/><text class="s" x="308" y="114">20 GB  ×2</text>
<text class="s m" x="20" y="162">+ one emoji</text>
<rect class="bxw" x="150" y="146" width="300" height="26"/><text class="s wa" x="160" y="164">40 GB  ×4</text>
<path class="ln" d="M150,40 V182"/>
<text class="s m" x="20" y="206">1, 2 or 4 bytes for every char in the string</text>
</svg>
<figcaption>Memory scales with the widest character: one emoji in 10 GB of ASCII makes the whole string four times larger.</figcaption>
</figure>

### Source 5: Python HOWTO — Unicode Support
**URL:** https://docs.python.org/3/howto/unicode.html

- `chr`/`ord` pair: `ord('é')` → U+00E9, `chr(0x6D)` → 'm'.
- `encode`/`decode` at the boundary.
- BOM: see utf-8-sig vs utf-8.
- `surrogateescape` for file names.
- The HOWTO is the canonical reference for Python Unicode.
- [checked]

---

## The Internal Layout

```
PyUnicodeObject (CPython 3.11+)
├── kind: 1u  (1, 2, or 4 bytes per char)
├── hash: -(i+h)  (cached or -1)
└── length: n

1-byte kind: Latin-1 (< 0x100)
2-byte kind: BMP (< 0x10000)
4-byte kind: Astral (≥ 0x10000)
```

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Three strings of three characters. 'hi!' uses 1 byte per character, 3 bytes. 'hi€' uses 2 bytes per character, 6 bytes, because € is U+20AC. 'hi' plus U+1F600 uses 4 bytes per character, 12 bytes."><title>Three strings of three characters. 'hi!' uses 1 byte per character, 3 bytes. 'hi€' uses 2 bytes per character, 6 bytes, because € is U+20AC. 'hi' plus U+1F600 uses 4 bytes per character, 12 bytes.</title><desc>PEP 393 picks one width for the whole string: the widest code point decides, so plain 'h' and 'i' grow too.</desc>
<text class="h" x="20" y="22">One wide char sets the kind for all</text>
<text class="s m" x="20" y="50">'hi!': all &lt; 0x100, 1-byte kind</text>
<rect class="bxo" x="20" y="58" width="30" height="32"/><text class="mono" x="35" y="79" text-anchor="middle">h</text>
<rect class="bxo" x="50" y="58" width="30" height="32"/><text class="mono" x="65" y="79" text-anchor="middle">i</text>
<rect class="bxo" x="80" y="58" width="30" height="32"/><text class="mono" x="95" y="79" text-anchor="middle">!</text>
<text class="s" x="400" y="79">3 bytes</text>
<text class="s m" x="20" y="124">'hi€': € is U+20AC, 2-byte kind</text>
<rect class="bx" x="20" y="132" width="60" height="32"/><text class="mono" x="50" y="153" text-anchor="middle">h</text>
<rect class="bx" x="80" y="132" width="60" height="32"/><text class="mono" x="110" y="153" text-anchor="middle">i</text>
<rect class="bxa" x="140" y="132" width="60" height="32"/><text class="mono ac" x="170" y="153" text-anchor="middle">€</text>
<text class="s" x="400" y="153">6 bytes</text>
<text class="s m" x="20" y="198">'hi' + U+1F600: astral, 4-byte kind</text>
<rect class="bxw" x="20" y="206" width="120" height="32"/><text class="mono" x="80" y="227" text-anchor="middle">h</text>
<rect class="bxw" x="140" y="206" width="120" height="32"/><text class="mono" x="200" y="227" text-anchor="middle">i</text>
<rect class="bxw" x="260" y="206" width="120" height="32"/><text class="mono wa" x="320" y="227" text-anchor="middle">U+1F600</text>
<text class="s wa" x="400" y="227">12 bytes</text>
<text class="s m" x="20" y="262">box width = bytes per char (data only, no header)</text>
</svg>
<figcaption>PEP 393 picks one width for the whole string: the widest code point decides, so plain 'h' and 'i' grow too.</figcaption>
</figure>

## The Math

- `sys.getsizeof('a')` = 49 bytes for C office 0-char string.
- 10GB ASCII + 1 emoji = x4 blowup.
- Python 2 str → Python 3 str: 6 bytes expansion.
- The internal layout is an implementation detail. It IS NOT an encoding.

## The API

- `chr(ord)` → `i → s` / `s → i`
- `encode(encoding)` → bytes
- `decode(encoding)` → str
- `codecs.BOM_UTF8` → `b'\xef\xbb\xbf'`
- `surrogateescape` → round-trip file names

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="The int 233 becomes the str 'é' with chr and back with ord. The str becomes the bytes C3 A9 with encode utf-8 and back with decode utf-8. Inside the str, CPython stores the single byte E9 in the 1-byte kind."><title>The int 233 becomes the str 'é' with chr and back with ord. The str becomes the bytes C3 A9 with encode utf-8 and back with decode utf-8. Inside the str, CPython stores the single byte E9 in the 1-byte kind.</title><desc>chr and ord move between int and str; encode and decode move between str and bytes, and the inner 1-byte form never reaches a file.</desc>
<defs><marker id="d017a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d017b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One character, three forms</text>
<rect class="bx" x="160" y="40" width="160" height="46" rx="6"/>
<text class="mono" x="240" y="60" text-anchor="middle">233</text>
<text class="s m" x="240" y="78" text-anchor="middle">int, U+00E9</text>
<path class="ln" d="M200,88 V146" marker-end="url(#d017a)"/><text class="s mono" x="190" y="122" text-anchor="end">chr</text>
<path class="ln" d="M280,148 V90" marker-end="url(#d017a)"/><text class="s mono" x="290" y="122">ord</text>
<rect class="bxa" x="160" y="150" width="160" height="46" rx="6"/>
<text class="mono" x="240" y="170" text-anchor="middle">'é'</text>
<text class="s m" x="240" y="188" text-anchor="middle">str: 1 code point</text>
<path class="ln dash" d="M320,173 H342"/>
<rect class="bx dash" x="344" y="150" width="126" height="46" rx="6"/>
<text class="s mono" x="407" y="168" text-anchor="middle">inside: E9</text>
<text class="s m" x="407" y="186" text-anchor="middle">1-byte kind</text>
<path class="la" d="M200,198 V256" marker-end="url(#d017b)"/><text class="s mono ac" x="190" y="232" text-anchor="end">encode('utf-8')</text>
<path class="la" d="M280,258 V200" marker-end="url(#d017b)"/><text class="s mono ac" x="290" y="232">decode('utf-8')</text>
<rect class="bxo" x="160" y="260" width="160" height="46" rx="6"/>
<text class="mono" x="240" y="280" text-anchor="middle">b'\xc3\xa9'</text>
<text class="s m" x="240" y="298" text-anchor="middle">bytes: 2 (UTF-8)</text>
<text class="s m" x="20" y="330">files get UTF-8 bytes, never the inner kind</text>
</svg>
<figcaption>chr and ord move between int and str; encode and decode move between str and bytes, and the inner 1-byte form never reaches a file.</figcaption>
</figure>

## Next targets

- 012: Codec errors (the error handlers)
- 013: NLP and tokenization (BPE, WordPiece, SentencePiece)
- 014: End-to-end pipeline (the data path)

---

<!-- Continue appending research findings as we go -->
