# 206 — Encode/decode design problems

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The **encode/decode design problem** (LeetCode 271, "Encode and Decode Strings") is: given a list of strings that may contain *any* of the 256 ASCII characters (including delimiters, digits, punctuation), implement two functions:
- `encode(strs)` — squeeze the list into **one string**,
- `decode(s)` — rebuild **exactly** the original list,

with the single contract `decode(encode(strs)) == strs` for *any* input, including empty lists and empty strings. "Design a way to squeeze a list of strings into a single string, then rebuild the original list from that single string. That is the entire task — no built-in `JSON.stringify`, no arrays of arrays sneaking through, just characters in and characters out." (YeetCode: https://www.yeetcode.in/blogs/dsa/encode-and-decode-strings)

This is a **design** problem, not a lookup: the hard part is *choosing a framing scheme* that distinguishes **structure** (lengths, separators) from **content** in a way the data can never imitate. "The scheme has to distinguish 'structure' (separators, lengths) from 'content' in a way the data can never imitate. Two standard ideas achieve this: **escape the delimiter** so content can never produce a real one, or **record each string's length** so the decoder reads by count instead of searching for a separator." (AlgoMaster: https://algomaster.io/learn/dsa/encode-and-decode-strings)

## Why the naive delimiter fails (the trap)

The first idea is `strs.join("#")` / `s.split("#")`. It passes the friendly example and "then dies the instant a word contains `#`. Encode `['a#b', 'c']` and you get 'a#b#c'. Split that on `#` and you get ['a', 'b', 'c'] — three strings where there were two. **The delimiter is indistinguishable from the data.**" "You can try to escape the delimiter, or pick a rarer character, but there is no character guaranteed to never appear in an arbitrary string. **Any pure-delimiter scheme is one hostile input away from breaking.**" (YeetCode.)

## The key insight: say how long before you say what

"Stop trying to find a separator the data can't contain. Instead, **announce the length of each string *before* the string itself, so the decoder never has to search for a boundary — it can count to it.**" The format per word: `[length]#[payload]`. "The `#` is not a separator between words anymore. It is a marker that ends the length number and says 'the payload starts on the next character.' When decoding, you read digits until you hit `#`, that gives you a number `n`, and then you grab **exactly `n` characters** — no scanning, no guessing. Whatever those `n` characters are, including more `#` symbols, they get copied verbatim." "This is the **length-prefix** pattern, and it is delimiter-collision-proof by construction." (YeetCode.)

The `#` exists to resolve exactly one ambiguity: *where the length digits end*. "The one ambiguity is where the length ends. Encoding `['hi','bye']` as '2hi3bye' leaves the decoder unable to tell the count 2 from the start of the content. A single separator between the length and the content resolves it: write '2#hi' and '3#bye'." (AlgoMaster.)

## The optimal solution (length-prefix, two-pointer decode)

```python
class Codec:
    def encode(self, strs: list[str]) -> str:
        return "".join(f"{len(s)}#{s}" for s in strs)

    def decode(self, s: str) -> list[str]:
        res, i = [], 0
        while i < len(s):
            j = i
            while s[j] != "#":          # scan digits for the length
                j += 1
            n = int(s[i:j])
            res.append(s[j+1 : j+1+n])  # payload: exactly n chars, starts after the #
            i = j + 1 + n               # teleport to the next chunk
        return res
```

"Two lines carry the whole idea. `s.substring(j + 1, j + 1 + length)` reads the payload starting right after the `#` and stops after exactly `length` characters — that slice is where delimiter safety comes from. Then `i = j + 1 + length` teleports the read pointer to the start of the next chunk, so the outer `while` loop processes one word per iteration." (YeetCode.)

**Proof it survives the hostile case:** encode `["a#b", "c"]` → `"3#a#b1#c"`. Decode: at `i=0`, scan to first `#` → length 3 → take `s[2:5] = "a#b"` (the inner `#` at index 3 is never inspected as a separator). At `i=5`, length 1 → `"c"`. Result `["a#b", "c"]`. "Even though s[3] is #, the decoder never treated it as a boundary, because it was busy counting out 3 payload characters, not searching for a separator." (YeetCode walkthrough table.)

## Complexity: both linear, and why the "nested" decode is not O(n²)

| Op | Time | Space | Why |
|---|---|---|---|
| encode | O(n) | O(n) | one pass appending each character once |
| decode | O(n) | O(n) | pointers `i` and `j` sweep once together |

where `n` = total characters (plus length-prefix overhead). "Decode looks like it has a nested loop, but it isn't quadratic: across the whole run, the inner `j` pointer only ever moves forward and never resets behind `i`. **Every character is visited a constant number of times, so both directions are linear.**" (YeetCode.) This is the same argument as the 201 running-scan / 205 two-pointer linearity: a pointer that only advances, inside a loop that jumps it forward, gives a total of one sweep.

## The three approaches (the design comparison)

AlgoMaster's page presents the three framing strategies and ranks them:

| # | Approach | Mechanism | Verdict |
|---|---|---|---|
| 1 | **Escaping the delimiter** | Pick `#`; literal `#` in content → `##`; terminator `#,`; decoder consumes `#` in pairs | Correct but fiddly: 3 decode cases, off-by-one in `#`-pair handling "silently corrupt[s] the output" |
| 2 | **Length-prefixed** (`len#payload`) | Read digits to `#`, parse, read exactly `n` chars | **Optimal** — "the standard solution", handles every edge case, real-world (HTTP/TCP/protobuf) |
| 3 | **Fixed-width length header** | 4 zero-padded digits (or 4 bytes) + payload; no `#`-scan at all | Pure index arithmetic, no inner search — but **capped** at 9999 and wastes 4 chars per string |

- **Escaping** works by the same trick CSV and JSON use ("CSV doubles a quote inside a quoted field, JSON writes `\"`"): "a literal `#` inside a string becomes `##`, and the two-character sequence `#,` marks the boundary... Because every real `#` in the content is doubled, a lone `#` followed by `,` can only be a separator, never part of the data." The invariant that makes it unambiguous: "every literal `#` sits at the start of an even-length run of `#`, so when the scanner reaches a `#` it always consumes two characters before re-checking." (AlgoMaster.)
- **Fixed-width** (the AlgoMonster Python/JS style): write the length as a fixed 4-char field (`f"{len(s):4}"` / 4 bytes big-endian), then the payload. "The format is self-describing: the first 4 characters are the length, the next N characters are the string... Decoding becomes pure index arithmetic with no inner search." Safe *only* because the constraint caps string length at 200 (fits in 3 digits). **The pitfall:** "The most critical pitfall in this implementation is that it assumes all strings have a length that can be represented in 4 digits (maximum 9999 characters)... If a string has 10,000 or more characters, the formatting `f\"{len(string):4}\"` will exceed the 4-character width, breaking the decoding logic." (AlgoMonster: https://algo.monster/liteproblems/271) — which is exactly why the *variable-width* `[digits]#` form is the robust answer: "The variable-length `[digits]#[payload]` format is the sweet spot: unbounded lengths, minimal overhead, and zero collision risk." (YeetCode FAQ.)

## The five common mistakes

1. **Bare delimiter with join/split** — "works in the demo, breaks on any string containing that character. There is no 'safe' delimiter for arbitrary text."
2. **`#` before the length** — "if the marker comes first, `s.substring(i, j)` is empty and `parseInt` returns NaN."
3. **Off-by-one on the payload slice** — payload starts at `j + 1`, not `j`; reading from `j` "prepends a stray `#` to every decoded word."
4. **Forgetting empty strings** — `""` encodes as `"0#"`; the decoder reads length 0 and pushes `""`. "Nothing special needed — but only because the length prefix handles it. A delimiter scheme would silently lose it." (YeetCode.)
5. **Assuming single-digit lengths / fixed width** — "Because you scan digits until `#` rather than reading one char, multi-digit lengths just work — but a fixed-width prefix would not." (YeetCode.)

## Where the pattern lives (the design payoff)

"This is the tiny protocol that real systems use everywhere — **HTTP bodies, network frames, binary file formats**." "Length-prefixing is how you frame data whenever a stream has no natural boundaries: **HTTP `Content-Length` headers, TCP message framing, protocol buffers, and most binary file formats** all announce a size before the bytes." (YeetCode.) The two-pointer decode (`i` anchors a window, `j` finds its far edge, then jumps) is "the same chunk-reading move you will use across string-parsing problems" — i.e., this pattern is the *framing* primitive, and the hash-map node's job is the *content* (the strings) it frames.

## The single fact

**An encode/decode design problem is a *framing* problem: pick a way to distinguish structure from content that the data can never imitate. The delimiter trap is real (`["a#b","c"]` → split gives 3 strings, not 2) because no single character is absent from arbitrary input; the fix is the **length-prefix protocol** — write `len#payload` for each string and decode by scanning digits to the first `#`, then reading *exactly* that many characters (two pointers `i`→`j`, then jump `i = j+1+len`, linear because pointers only advance), which makes the payload delimiter-collision-proof *by construction* even when the payload itself contains the `#`. The two alternatives — **escaping** (double literal `#`, CSV/JSON-style; correct but 3-case fiddly decode) and **fixed-width header** (4 digits/bytes + payload; pure index arithmetic, no scan, but capped at 9999 and wasteful) — are the design options you must compare, and length-prefixing wins as "the standard solution" because it is unbounded, minimal-overhead, and zero-collision-risk; it is the same framing primitive as HTTP `Content-Length`, TCP message framing, and Protocol Buffers, and its five classic bugs are bare-delimiter, `#`-before-length, `j+1` off-by-one, dropped empty strings (`""`→`"0#"`), and fixed-width/single-digit assumptions.**

## What is still missing

- A **binary fixed-width decode** walkthrough (the 4-byte big-endian JS variant in AlgoMonster) on a concrete string — the code is there, no hand-traced byte-by-byte example. (Lab work.)
- An **escaping decode** worked example with the 3-case scanner (`##` vs `#,` vs other) traced on a hostile input — AlgoMaster gives the invariant but the code is behind the premium wall. (Lab work.)
- The **round-trip invariant stated as a theorem** (encode is injective / decode is a left-inverse: decode∘encode = identity) with a proof sketch — the sources assert correctness, none prove it. (Lab work.)
- A **byte-level (not string-level)** version: how the same protocol works over bytes where "characters" are 8-bit and lengths are 2/4-byte big-endian (the protobuf/HTTP case) — the pattern page names it, no source here does it. (Lab work.)
- The next item: 207 "Singly vs doubly linked lists."

## Next targets

- Item 207: "Singly vs doubly linked lists"
- Item 208: (next in ledger)
