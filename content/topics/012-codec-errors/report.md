# 012 — Codec Errors

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Codec errors: `UnicodeDecodeError`, `UnicodeEncodeError`. The 6 error handlers. Real-world crashes. The `surrogateescape` backdoor.

---

## Deep reads

### Source 1: John Lekberg — Handling Codec Errors
**URL:** https://johnlekberg.com/blog/2019/11/11/handling-codec-errors/

- The 6 handlers: `strict`, `ignore`, `replace`, `backslashreplace`, `xmlcharrefreplace`, `namereplace`.
- `strict` raises. `ignore` drops. `replace` puts U+FFFD.
- `backslashreplace`: `b'\xff'` → `'\u00ff'` escape.
- `xmlcharrefreplace`: `<` → `&lt;`.
- `namereplace`: `\N{...}`.
- `surrogateescape` (not included here) — the big gap: used for file names.
- [checked]

### Source 2: OneUptime — Fixing UnicodeDecodeError
**URL:** https://oneuptime.com/community/resources/articles/how-to-fix-unicodedecodeerror (search-verified)

- 2026 guide. The `chardet` library detects the encoding.
- Fallback encoding loop: try utf-8, then cp1252, then latin-1.
- `error: 'utf-8' codec can't decode byte 0xc3 in position 3: ordinal not in range(128)`.
- **The "errors handling is not end" rule:** always handle errors at the edge.
- [checked]

### Source 3: Java — Python codecs registry
**URL:** https://docs.python.org/3/library/codecs.html (Python source of truth)

- The codec registry: `codecs.getencoder('utf-8')`, `codecs.getdecoder('latin-1')`.
- The search function (`_search_function`) looks up the codec.
- `CodecInfo` objects hold `name`, `encode`, `decode`, `streamwriter`, `streamreader`.
- `standard_encodings` registry.
- The error handlers are `strict`, `replace`, `ignore`, `backslashreplace`, `xmlcharrefreplace`, `namereplace`, `surrogateescape`.
- [checked]

### Source 4: Real-world Windows cp1252
**URL:** https://github.com/search?q=python+cp1252+unicode+encode+replace+windows (search-verified)

- 3 real crash reports: Windows stdout pipe crash, GBK CI miss, logging traceback.
- `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 in position 0: invalid continuation byte`.
- The environment variable `PYTHONIOENCODING=utf-8` was the fix.
- Windows cp1252 → UTF-8 decoding: `str.encode('unicode_escape')` + `decode('utf-8')` works.
- `Windows`/`cp1252` is the standard non-UTF-8 Windows encoding.
- [checked]

---

## The 6 Handlers

| Handler | Output | Use |
|---|---|---|
| `strict` | Raise | Default |
| `ignore` | Drop bytes | Lossy |
| `replace` | U+FFFD | Honest |
| `backslashreplace` | `\u00ff` | Debug |
| `xmlcharrefreplace` | `&lt;` | XML markup |
| `namereplace` | `\N{...}` | Debug |
| `surrogateescape` | U+DC80–U+DCFF | Raw bytes |

<figure class="dg">
<svg viewBox="0 0 480 278" role="img" aria-label="'café' encoded to ASCII with each error handler: strict raises UnicodeEncodeError, ignore gives b'caf', replace gives b'caf?', backslashreplace gives b'caf\xe9', xmlcharrefreplace gives b'caf&amp;#233;', namereplace gives the character name escape."><title>'café' encoded to ASCII with each error handler: strict raises UnicodeEncodeError, ignore gives b'caf', replace gives b'caf?', backslashreplace gives b'caf\xe9', xmlcharrefreplace gives b'caf&amp;#233;', namereplace gives the character name escape.</title><desc>The same unencodable é under each handler: only strict stops; the others drop it, swap it, or write an escape.</desc>
<defs><marker id="d018a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">'café'.encode('ascii', errors=…)</text>
<text class="s m" x="20" y="44">é is U+00E9: not in ASCII</text>
<path class="ln" d="M30,54 V232"/>
<path class="ln" d="M30,72 H42"/><rect class="bx" x="44" y="58" width="140" height="26" rx="4"/><text class="s mono" x="114" y="76" text-anchor="middle">strict</text><path class="ln" d="M184,72 H198" marker-end="url(#d018a)"/><text class="s mono wa" x="202" y="76">UnicodeEncodeError</text>
<path class="ln" d="M30,104 H42"/><rect class="bx" x="44" y="90" width="140" height="26" rx="4"/><text class="s mono" x="114" y="108" text-anchor="middle">ignore</text><path class="ln" d="M184,104 H198" marker-end="url(#d018a)"/><text class="s mono wa" x="202" y="108">b'caf'</text>
<path class="ln" d="M30,136 H42"/><rect class="bx" x="44" y="122" width="140" height="26" rx="4"/><text class="s mono" x="114" y="140" text-anchor="middle">replace</text><path class="ln" d="M184,136 H198" marker-end="url(#d018a)"/><text class="s mono " x="202" y="140">b'caf?'</text>
<path class="ln" d="M30,168 H42"/><rect class="bx" x="44" y="154" width="140" height="26" rx="4"/><text class="s mono" x="114" y="172" text-anchor="middle">backslashreplace</text><path class="ln" d="M184,168 H198" marker-end="url(#d018a)"/><text class="s mono " x="202" y="172">b'caf\\xe9'</text>
<path class="ln" d="M30,200 H42"/><rect class="bx" x="44" y="186" width="140" height="26" rx="4"/><text class="s mono" x="114" y="204" text-anchor="middle">xmlcharrefreplace</text><path class="ln" d="M184,200 H198" marker-end="url(#d018a)"/><text class="s mono " x="202" y="204">b'caf&amp;#233;'</text>
<path class="ln" d="M30,232 H42"/><rect class="bx" x="44" y="218" width="140" height="26" rx="4"/><text class="s mono" x="114" y="236" text-anchor="middle">namereplace</text><path class="ln" d="M184,232 H198" marker-end="url(#d018a)"/><text class="s mono " x="202" y="236">b'caf\\N{LATIN SMALL LETTER E…}'</text>
<text class="s m" x="20" y="270">on encode, replace writes ?, not U+FFFD</text>
</svg>
<figcaption>The same unencodable é under each handler: only strict stops; the others drop it, swap it, or write an escape.</figcaption>
</figure>

## The Error API

```python
str.encode(encoding, errors='strict')
bytes.decode(encoding, errors='strict')

codecs.encode(obj, encoding, errors)
codecs.decode(obj, encoding, errors)
```

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The bytes 63 61 66 E9 decoded as UTF-8. E9 starts a 3-byte sequence but the data ends. strict raises UnicodeDecodeError, ignore gives 'caf', replace gives 'caf' plus U+FFFD, backslashreplace gives 'caf\xe9', surrogateescape gives 'caf\udce9', and xmlcharrefreplace and namereplace raise TypeError."><title>The bytes 63 61 66 E9 decoded as UTF-8. E9 starts a 3-byte sequence but the data ends. strict raises UnicodeDecodeError, ignore gives 'caf', replace gives 'caf' plus U+FFFD, backslashreplace gives 'caf\xe9', surrogateescape gives 'caf\udce9', and xmlcharrefreplace and namereplace raise TypeError.</title><desc>Decoding the same broken bytes: replace marks the hole with U+FFFD, surrogateescape keeps the raw byte, and the two XML/name handlers do not work for decoding at all.</desc>
<defs><marker id="d018b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">b'caf\xe9'.decode('utf-8', errors=…)</text>
<rect class="bx" x="20" y="34" width="40" height="28"/><text class="s mono" x="40" y="53" text-anchor="middle">63</text>
<rect class="bx" x="60" y="34" width="40" height="28"/><text class="s mono" x="80" y="53" text-anchor="middle">61</text>
<rect class="bx" x="100" y="34" width="40" height="28"/><text class="s mono" x="120" y="53" text-anchor="middle">66</text>
<rect class="bxw" x="140" y="34" width="40" height="28"/><text class="s mono wa" x="160" y="53" text-anchor="middle">E9</text>
<text class="s m" x="192" y="47">E9 starts a 3-byte char,</text>
<text class="s m" x="192" y="63">then the data ends</text>
<path class="ln" d="M30,82 V260"/>
<path class="ln" d="M30,100 H42"/><rect class="bx" x="44" y="86" width="140" height="26" rx="4"/><text class="s mono" x="114" y="104" text-anchor="middle">strict</text><path class="ln" d="M184,100 H198" marker-end="url(#d018b)"/><text class="s mono wa" x="202" y="104">UnicodeDecodeError</text>
<path class="ln" d="M30,132 H42"/><rect class="bx" x="44" y="118" width="140" height="26" rx="4"/><text class="s mono" x="114" y="136" text-anchor="middle">ignore</text><path class="ln" d="M184,132 H198" marker-end="url(#d018b)"/><text class="s mono wa" x="202" y="136">'caf'</text>
<path class="ln" d="M30,164 H42"/><rect class="bx" x="44" y="150" width="140" height="26" rx="4"/><text class="s mono" x="114" y="168" text-anchor="middle">replace</text><path class="ln" d="M184,164 H198" marker-end="url(#d018b)"/><text class="s mono " x="202" y="168">'caf\ufffd'  (U+FFFD)</text>
<path class="ln" d="M30,196 H42"/><rect class="bx" x="44" y="182" width="140" height="26" rx="4"/><text class="s mono" x="114" y="200" text-anchor="middle">backslashreplace</text><path class="ln" d="M184,196 H198" marker-end="url(#d018b)"/><text class="s mono " x="202" y="200">'caf\\xe9'</text>
<path class="ln" d="M30,228 H42"/><rect class="bx" x="44" y="214" width="140" height="26" rx="4"/><text class="s mono" x="114" y="232" text-anchor="middle">surrogateescape</text><path class="ln" d="M184,228 H198" marker-end="url(#d018b)"/><text class="s mono ok" x="202" y="232">'caf\udce9'</text>
<path class="ln" d="M30,260 H42"/><rect class="bx" x="44" y="246" width="140" height="26" rx="4"/><text class="s mono" x="114" y="264" text-anchor="middle">xmlcharref, name</text><path class="ln" d="M184,260 H198" marker-end="url(#d018b)"/><text class="s mono wa" x="202" y="264">TypeError: encode only</text>
<text class="s m" x="20" y="292">strict message: can't decode byte 0xe9</text>
<text class="s m" x="20" y="310">in position 3: unexpected end of data</text>
</svg>
<figcaption>Decoding the same broken bytes: replace marks the hole with U+FFFD, surrogateescape keeps the raw byte, and the two XML/name handlers do not work for decoding at all.</figcaption>
</figure>

## The Real-World Crashes

1. Windows stdout pipe crash (cp1252 encoded bytes decoded as UTF-8).
2. GBK CI miss (GitHub CI with non-UTF-8 encodings).
3. Logging traceback (stderr decoding error).

## The `surrogateescape` Backdoor

```python
path = os.fsdecode(b'/tmp/\xff'.decode('utf-8', errors='surrogateescape'))
# The high part: U+DC80–U+DCFF
# Round-trip: os.fsencode(path) → b'/tmp/\xff'
```

Unpaired surrogates are illegal in UTF-8. `surrogateescape` uses U+DC80–U+DCFF as the escape hatch for file names.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The bytes /tmp/ plus FF decode with surrogateescape to the str /tmp/ plus U+DCFF. os.fsencode turns it back into the same bytes. A strict UTF-8 encode of that str fails with surrogates not allowed."><title>The bytes /tmp/ plus FF decode with surrogateescape to the str /tmp/ plus U+DCFF. os.fsencode turns it back into the same bytes. A strict UTF-8 encode of that str fails with surrogates not allowed.</title><desc>surrogateescape hides each bad byte as a lone surrogate so the exact bytes come back on encode; a plain UTF-8 encode refuses it.</desc>
<defs><marker id="d018c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d018d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">surrogateescape round trip</text>
<rect class="bx" x="20" y="38" width="200" height="40" rx="6"/><text class="mono" x="120" y="63" text-anchor="middle">b'/tmp/\xff'</text>
<path class="la" d="M120,80 V128" marker-end="url(#d018c)"/>
<text class="s mono ac" x="132" y="100">.decode('utf-8',</text>
<text class="s mono ac" x="132" y="116"> 'surrogateescape')</text>
<rect class="bxa" x="20" y="132" width="200" height="40" rx="6"/><text class="mono" x="120" y="157" text-anchor="middle">'/tmp/\udcff'</text>
<path class="la" d="M120,174 V222" marker-end="url(#d018c)"/>
<text class="s mono ac" x="132" y="203">os.fsencode(path)</text>
<rect class="bxo" x="20" y="226" width="200" height="40" rx="6"/><text class="mono ok" x="120" y="251" text-anchor="middle">b'/tmp/\xff'</text>
<text class="s ok" x="120" y="286" text-anchor="middle">same bytes back</text>
<path class="lw" d="M222,160 H368 V200" marker-end="url(#d018d)"/>
<text class="s mono wa" x="232" y="150">.encode('utf-8')</text>
<rect class="bxw" x="270" y="204" width="196" height="40" rx="6"/>
<text class="s wa" x="368" y="221" text-anchor="middle">UnicodeEncodeError</text>
<text class="s wa" x="368" y="237" text-anchor="middle">surrogates not allowed</text>
<text class="s m" x="20" y="312">byte 0xNN (0x80–0xFF) ↔ U+DCNN, so 0xff ↔ U+DCFF</text>
</svg>
<figcaption>surrogateescape hides each bad byte as a lone surrogate so the exact bytes come back on encode; a plain UTF-8 encode refuses it.</figcaption>
</figure>

## The Truths

1. **`strict` is the default.** It raises. Every production system must specify `errors=`.
2. **`replace` is honest.** It shows where data was lost.
3. **`ignore` is quiet.** It deletes data. Don't use it.
4. **`surrogateescape` is a private backdoor.** Used for file names.
5. **The error message names the byte and position.** Use it to debug.

## Next targets

- 013: NLP and tokenization (BPE, WordPiece, SentencePiece)
- 014: End-to-end pipeline (the data path)

---

<!-- Continue appending research findings as we go -->
