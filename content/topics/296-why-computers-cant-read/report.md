# 296 — Why Computers Can't Read

**Part:** 08 NLP & Applications > Text Pipeline: Raw Text to Tokens
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## What we are looking at

A computer never reads a letter. It moves numbers: bytes in a file, integers in a string, ids in a vocabulary, vectors in a model. Every step between "café" on screen and a meaning in a model is a convention that people agreed on, and every convention has edge cases.

So "why computers can't read" is not one problem. It is a stack of them:

1. **Bytes** — a file is just bytes; an encoding decides which text they mean.
2. **Code points** — Unicode gives every character a number, but one visible character can be several numbers.
3. **Equality** — the same word can be spelled with different code points, and different words can look identical.
4. **Words** — there is no universal definition of a word; some languages have no spaces.
5. **Tokens** — models read subword pieces from a fixed vocabulary, not letters.
6. **Meaning** — a string is ambiguous, and symbols only point to other symbols unless something grounds them.

Each layer is covered below. The short version: computers are excellent at the mechanical layers (exact bytes, exact ids, exact matching) and have no access to the last layer at all. Everything a model "understands" has to be learned from co-occurrence of the mechanical layers.

---

## Deep reads

### Source 1: The Unicode Standard, an introduction

**URL:** https://www.unicode.org/standard/principles.html

- Unicode is a character encoding standard: it assigns each abstract character a code point. Code points run from 0 to 0x10FFFF.
- It distinguishes a **character** (an abstract entity) from a **glyph** (the visual shape a font draws). One character may have many glyphs; one glyph may serve many characters.
- The standard defines code elements and their properties, not fonts or glyphs. More than 135,000 characters are assigned.
- It defines three encoding forms (UTF-8, UTF-16, UTF-32) and normalization forms, which give equivalent strings a unique representation.
- Key point for this topic: text is defined at the level of code points. What a human reads is a rendering; what a computer stores is the code point sequence.

### Source 2: RFC 3629, UTF-8

**URL:** https://www.rfc-editor.org/rfc/rfc3629 (Yergeau, 2003)

- UTF-8 encodes code points U+0000..U+10FFFF in 1 to 4 octets:
  - `0xxxxxxx` (1 byte, ASCII unchanged)
  - `110xxxxx 10xxxxxx` (2 bytes)
  - `1110xxxx 10xxxxxx 10xxxxxx` (3 bytes)
  - `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` (4 bytes)
- Plain ASCII is valid UTF-8, which is why English text survived the move from ASCII files.
- Surrogates (U+D800..U+DFFF) are not valid UTF-8; they are not scalar values.
- The security considerations warn that decoders must reject invalid and non-shortest ("overlong") forms. If they don't, the same character has several byte encodings, and a filter that checks one form can be bypassed with another.
- The same visible text can still be several byte strings even in valid UTF-8, because the code points themselves can differ (é as one code point vs e + combining accent). UTF-8 is a bijection between *code point sequences* and bytes, not between *what you see* and bytes.

### Source 3: UAX #15, Unicode Normalization Forms

**URL:** https://www.unicode.org/reports/tr15/ (Unicode 18.0.0, rev 58)

- Two characters can be **canonically equivalent**: they have the same meaning for text processing but different code points (é vs e + U+0301). **Compatibility equivalence** is weaker: it also folds things like ligatures, full-width forms and superscripts.
- Four forms: **NFD** (canonical decomposition), **NFC** (decomposition then canonical composition), **NFKD** (compatibility decomposition), **NFKC** (compatibility decomposition then composition).
- "None of the Normalization Forms are closed under string concatenation." Normalizing the pieces and then joining them can give a different result than normalizing the whole. Normalize after assembling text, not only before.
- NFKC and NFKD "must not be blindly applied to arbitrary text": they erase distinctions (ℌ → H, ① → 1, ㎏ → kg). Good for search and matching, bad for storing what the user wrote.
- Practical rule: pick a form for storage/interchange (NFC is the usual convention) and a form for matching, and don't mix them silently.

### Source 4: Python Unicode HOWTO

**URL:** https://docs.python.org/3/howto/unicode.html

- A code point is a number 0..0x10FFFF; an encoding is the rules that map code points to bytes.
- Python `str` is a sequence of code points, so `len(s)` counts code points, not bytes and not visible characters.
- `s.encode("utf-8")` / `b.decode("utf-8")` convert. `errors=` decides what happens on bad input: `strict` raises, `replace` inserts U+FFFD, `ignore` drops, `backslashreplace` escapes.
- `casefold()` is the aggressive form of `lower()` for caseless matching: `"ß".casefold() == "ss"`.
- Compare normalized strings: `unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)`.
- The advice: work with Unicode strings internally, decode input as early as possible, encode output as late as possible. There is no text file without an encoding.

### Source 5: UTS #39, Unicode Security Mechanisms

**URL** https://www.unicode.org/reports/tr39/

- "While a machine has no difficulty distinguishing between any two different character sequences, it could be very difficult for humans to recognize and distinguish identifiers."
- **Confusables**: characters from different scripts that look alike (Latin `a` U+0061 vs Cyrillic `а` U+0430; digit `1` vs letter `l`).
- The **skeleton** algorithm (NFD, remove default-ignorable code points, map to prototypes) turns confusable strings into a comparable form. Mixed-script detection and restriction levels help decide what an identifier is allowed to contain.
- The asymmetry is the point: machines see exact code points and miss the visual confusion; humans see the shape and miss the code point difference.

### Source 6: Speech and Language Processing, ch. 2 "Words and Tokens" (Jurafsky & Martin)

**URL:** https://web.stanford.edu/~jurafsky/slp3/2.pdf

- "What is a word? Is um a word?" Even in English, words are not a clean category: `I'm` is one orthographic word but two grammatical ones.
- Chinese, Japanese and Thai "simply don't have orthographic words at all" in the sense that they don't use spaces to mark word boundaries.
- The same Chinese sentence 姚明进入总决赛 is 3 words under the Chinese Treebank definition, 5 words under the Peking University standard, or 7 characters if you ignore words. All are defensible.
- Vocabulary grows without bound as the corpus grows (Heaps' / Herdan's law, |V| = k·N^β, with β around 0.44–0.56). So no fixed word vocabulary ever covers all words.
- That is why models use **subwords**: BPE (Sennrich et al., 2016) or Unigram LM (Kudo, 2018). BPE starts from characters (or bytes), counts adjacent pairs, merges the most frequent pair, and repeats k times. The vocabulary is the starting symbols plus k merged tokens.
- BPE is usually trained per pre-segmented word (so merges don't cross spaces), on UTF-8 bytes. With 256 base byte values there are no unknown tokens, though merges can create rare illegal UTF-8 sequences across character boundaries.
- BPE encoding replays the learned merges in the order they were learned, not by re-counting on the test text.
- Real tokenizers use 50k, 100k or even 200k tokens. Multilingual tokenizers are dominated by English because the training text is.

### Source 7: Hugging Face, Summary of the tokenizers

**URL:** https://huggingface.co/docs/transformers/en/tokenizer_summary

- Three subword algorithms are in common use: **BPE**, **Unigram**, and **WordPiece**.
- BPE merges frequent pairs; WordPiece chooses merges that maximize the likelihood of the training data (it uses a `##` prefix for continuation pieces); Unigram starts from a large vocabulary and removes pieces that hurt a unigram language model.
- Byte-level BPE starts from the 256 possible bytes, so every string is representable.

### Source 8: BPE and SentencePiece papers

**URLs:** https://arxiv.org/abs/1508.07909 (Sennrich, Haddow, Birch, 2016) · https://arxiv.org/abs/1808.06226 (Kudo & Richardson, 2018)

- Sennrich et al. introduced subword units for neural machine translation to handle rare and unknown words instead of backing off to a dictionary.
- SentencePiece runs subword training directly on raw text, treating the input as a raw character sequence, so it does not depend on language-specific pre-tokenization. It includes both BPE and Unigram models.

### Source 9: What "meaning" would even mean

**URLs:** https://arxiv.org/abs/cs/9906002 (Harnad, 1990) · https://en.wikipedia.org/wiki/Chinese_room · https://aclanthology.org/2020.acl-main.463/ (Bender & Koller, 2020)

- Harnad: "How can the semantic interpretation of a formal symbol system be made intrinsic to the system, rather than just parasitic on the meanings in our heads?" The problem is like "trying to learn Chinese from a Chinese/Chinese dictionary alone."
- Searle's Chinese room (1980): a person follows rules to produce perfect Chinese answers without understanding Chinese. The argument claims that executing a program cannot by itself produce understanding.
- Bender & Koller: a model trained only on form (the distribution of strings) cannot learn meaning; meaning ties form to communicative intent and the world.
- These are philosophical claims, not settled engineering facts. What is not controversial: a string-to-string model has no direct access to the things strings refer to. Whatever meaning it captures must come from patterns in the data.

### Source 10: Ambiguity and word senses

**URLs:** https://en.wikipedia.org/wiki/Word-sense_disambiguation · https://en.wikipedia.org/wiki/Ambiguity

- A word can have several senses ("bank": financial institution, river edge). Word-sense disambiguation is the task of choosing the sense in context.
- Ambiguity is not just lexical: "I saw the man with the telescope" has two syntactic readings (he had the telescope, or I used it).
- Humans resolve this with context and world knowledge, usually subconsciously. Models have to learn it from data.

---

## The layers, one by one

### Layer 1: bytes

A file on disk has no idea it is text. It is a sequence of bytes, and an encoding is the contract that says what those bytes mean. UTF-8 is the dominant contract, and it has one nice property: ASCII is a subset, so an old English text file is usually valid UTF-8 by accident.

The consequences:

- **No encoding, no text.** Reading bytes without knowing the encoding gives mojibake (`cafÃ©`), not "the text".
- **Invalid bytes exist.** A truncated UTF-8 sequence has no code point. Programmers choose what to do: raise, insert U+FFFD, drop.
- **Bytes are not characters.** A 5-byte string can be 4 characters ("café" in NFC), and a 25-byte string can be one visible glyph (the family emoji).

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Six representations of the word café: what you see, four characters, four code points, five UTF-8 bytes, two tokens with ids 936 and 59958, and two embedding vectors for the model.">
<defs><marker id="r296aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One word, six representations</text>
<rect class="bx" x="20" y="44" width="300" height="32" rx="5"/>
<text x="32" y="65">what you see: café</text>
<text class="s m" x="336" y="65">human</text>
<path class="ln" d="M170,76 V88" marker-end="url(#r296aa)"/>
<rect class="bx" x="20" y="92" width="300" height="32" rx="5"/>
<text x="32" y="113">characters: c a f é</text>
<text class="s m" x="336" y="113">script</text>
<path class="ln" d="M170,124 V136" marker-end="url(#r296aa)"/>
<rect class="bx" x="20" y="140" width="300" height="32" rx="5"/>
<text class="mono s" x="32" y="161">code points: 63 61 66 E9</text>
<text class="s m" x="336" y="161">Unicode</text>
<path class="ln" d="M170,172 V184" marker-end="url(#r296aa)"/>
<rect class="bxa" x="20" y="188" width="300" height="32" rx="5"/>
<text class="mono s" x="32" y="209">UTF-8: 63 61 66 C3 A9</text>
<text class="s m" x="336" y="209">5 bytes</text>
<path class="la" d="M170,220 V232" marker-end="url(#r296aa)"/>
<rect class="bxa" x="20" y="236" width="300" height="32" rx="5"/>
<text class="mono s" x="32" y="257">tokens: 'ca' 'fé'</text>
<text class="s m" x="336" y="257">ids 936, 59958</text>
<path class="la" d="M170,268 V280" marker-end="url(#r296aa)"/>
<rect class="bxa" x="20" y="284" width="300" height="32" rx="5"/>
<text x="32" y="305">what the model gets: 2 vectors</text>
<text class="s m" x="336" y="305">model</text>
<text class="s m" x="20" y="344">The machine only moves numbers: bytes, ids, vectors.</text>
<text class="s m" x="20" y="364">The top rows are conventions we agreed on.</text>
</svg>
<figcaption>Each arrow is a convention, not a discovery: the same word is 4 characters, 4 code points, 5 bytes, 2 tokens.</figcaption>
</figure>

### Layer 2: code points are not characters

Unicode gives every abstract character a number. But what a human calls "one character" (a grapheme cluster) can be many code points:

- `é` is either U+00E9 (one code point) or `e` + U+0301 (two).
- The family emoji 👨‍👩‍👧‍👦 is 4 emoji code points joined by 3 zero-width joiners: 7 code points, 25 UTF-8 bytes, one glyph (when the font supports it).
- The flag 🇮🇳 is two regional indicator letters.
- `"İ".lower()` in Python returns `i` + U+0307: two code points, because the Turkish capital I carries a dot that must be preserved when lowercasing.

So `len(s)` in Python counts code points. That is the right count for storage and the wrong count for "how many characters does a person see".

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Four visible characters and their code points: é is e plus U+0301, the family emoji is 7 code points made of four emoji and three zero-width joiners, the flag is two regional indicators, and lowercased İ is i plus U+0307.">
<text class="h" x="20" y="24">One glyph, many code points</text>
<text x="20" y="68">é</text>
<rect class="bx" x="120" y="48" width="40" height="28" rx="4"/><text class="mono s" x="140" y="67" text-anchor="middle">e</text>
<text class="m" x="164" y="68">+</text>
<rect class="bx" x="180" y="48" width="80" height="28" rx="4"/><text class="mono s" x="220" y="67" text-anchor="middle">U+0301</text>
<text class="s m" x="460" y="68" text-anchor="end">2 cp, 1 grapheme</text>
<text x="20" y="130">family</text>
<rect class="bx" x="120" y="114" width="40" height="28" rx="4"/><text class="s" x="140" y="133" text-anchor="middle">man</text>
<rect class="bx" x="164" y="114" width="40" height="28" rx="4"/><text class="s" x="184" y="133" text-anchor="middle">ZWJ</text>
<rect class="bx" x="208" y="114" width="40" height="28" rx="4"/><text class="s" x="228" y="133" text-anchor="middle">woman</text>
<rect class="bx" x="252" y="114" width="40" height="28" rx="4"/><text class="s" x="272" y="133" text-anchor="middle">ZWJ</text>
<rect class="bx" x="296" y="114" width="40" height="28" rx="4"/><text class="s" x="316" y="133" text-anchor="middle">girl</text>
<rect class="bx" x="340" y="114" width="40" height="28" rx="4"/><text class="s" x="360" y="133" text-anchor="middle">ZWJ</text>
<rect class="bx" x="384" y="114" width="40" height="28" rx="4"/><text class="s" x="404" y="133" text-anchor="middle">boy</text>
<text class="s m" x="120" y="162">7 code points (4 emoji + 3 joiners), 25 UTF-8 bytes, 1 grapheme</text>
<text x="20" y="210">flag</text>
<rect class="bx" x="120" y="190" width="40" height="28" rx="4"/><text class="mono s" x="140" y="209" text-anchor="middle">RI I</text>
<rect class="bx" x="164" y="190" width="40" height="28" rx="4"/><text class="mono s" x="184" y="209" text-anchor="middle">RI N</text>
<text class="s m" x="460" y="210" text-anchor="end">2 cp, 1 grapheme</text>
<text x="20" y="258">İ.lower()</text>
<rect class="bx" x="120" y="238" width="40" height="28" rx="4"/><text class="mono s" x="140" y="257" text-anchor="middle">i</text>
<rect class="bx" x="164" y="238" width="80" height="28" rx="4"/><text class="mono s" x="204" y="257" text-anchor="middle">U+0307</text>
<text class="s m" x="460" y="258" text-anchor="end">2 cp, 1 grapheme</text>
</svg>
<figcaption>What a person sees as one character is a sequence of code points; the count depends on which unit you ask for.</figcaption>
</figure>

### Layer 3: equality is a decision

Two strings can look identical and be different:

- **Normalization**: `"café"` (NFC, U+00E9) vs `"cafe\u0301"` (NFD). Python says they are unequal. Normalize both to NFC and they are equal.
- **Case**: `"Straße".lower()` is `"straße"`, but `"Straße".casefold()` is `"strasse"`. Casefolding is the one to use for caseless matching.
- **Confusables**: Latin `a` U+0061 and Cyrillic `а` U+0430 are different strings that render the same in most fonts. No normalization will merge them; UTS #39's skeleton is the tool for that.

There is no single "correct" equality. There is only equality **after a stated normalization**. Code that compares raw strings is making an implicit choice.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Four pairs of strings that look related. café in NFC and café in NFD become equal after NFC. Straße and STRASSE become strasse after casefold. Cyrillic a and Latin a have the same skeleton but are never equal. hello and leading-space hello tokenize differently.">
<defs><marker id="r296ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Same look, different string</text>
<text class="s m" x="20" y="44">Normalization</text>
<rect class="bx" x="20" y="52" width="110" height="36" rx="5"/><text class="mono s" x="75" y="75" text-anchor="middle">café</text>
<rect class="bx" x="140" y="52" width="150" height="36" rx="5"/><text class="mono s" x="215" y="75" text-anchor="middle">cafe + U+0301</text>
<path class="ln" d="M292,70 H326" marker-end="url(#r296ba)"/>
<text class="s m" x="309" y="62" text-anchor="middle">NFC</text>
<rect class="bxo" x="330" y="52" width="130" height="36" rx="5"/><text class="s" x="395" y="75" text-anchor="middle">equal strings</text>
<text class="s m" x="20" y="118">Case</text>
<rect class="bx" x="20" y="126" width="110" height="36" rx="5"/><text class="mono s" x="75" y="149" text-anchor="middle">Straße</text>
<rect class="bx" x="140" y="126" width="150" height="36" rx="5"/><text class="mono s" x="215" y="149" text-anchor="middle">STRASSE</text>
<path class="ln" d="M292,144 H326" marker-end="url(#r296ba)"/>
<text class="s m" x="309" y="136" text-anchor="middle">casefold</text>
<rect class="bxo" x="330" y="126" width="130" height="36" rx="5"/><text class="mono s" x="395" y="149" text-anchor="middle">strasse</text>
<text class="s m" x="20" y="192">Look-alikes</text>
<rect class="bx" x="20" y="200" width="110" height="36" rx="5"/><text class="mono s" x="75" y="223" text-anchor="middle">а U+0430</text>
<rect class="bx" x="140" y="200" width="150" height="36" rx="5"/><text class="mono s" x="215" y="223" text-anchor="middle">a U+0061</text>
<path class="ln" d="M292,218 H326" marker-end="url(#r296ba)"/>
<text class="s m" x="309" y="210" text-anchor="middle">UTS #39</text>
<rect class="bxw" x="330" y="200" width="130" height="36" rx="5"/><text class="s" x="395" y="223" text-anchor="middle">same skeleton</text>
<text class="s m" x="20" y="266">Tokenization</text>
<rect class="bx" x="20" y="274" width="110" height="36" rx="5"/><text class="mono s" x="75" y="297" text-anchor="middle">hello</text>
<rect class="bx" x="140" y="274" width="150" height="36" rx="5"/><text class="mono s" x="215" y="297" text-anchor="middle"> hello</text>
<path class="ln" d="M292,292 H326" marker-end="url(#r296ba)"/>
<text class="s m" x="309" y="284" text-anchor="middle">BPE</text>
<rect class="bxw" x="330" y="274" width="130" height="36" rx="5"/><text class="s" x="395" y="297" text-anchor="middle">different ids</text>
</svg>
<figcaption>Equality always depends on a normalization; pick one on purpose and write it down.</figcaption>
</figure>

### Layer 4: what is a word?

Three separate problems hide here:

1. **No spaces in some writing systems.** Chinese, Japanese and Thai don't mark word boundaries with spaces. The same Chinese sentence can be 3 words, 5 words or 7 characters depending on the standard you follow.
2. **Spaces are not enough in English either.** `New York` is two orthographic words but one name; `isn't` is one orthographic word but `is` + `n't`; `U.S.A.` contains periods that are not sentence ends.
3. **Vocabulary is unbounded.** New words, names and typos keep appearing (Heaps' law). A model with a fixed word list will always meet unknown words.

That is why NLP moved from words to **subwords**: units that are common enough to be in a fixed vocabulary but small enough to build any word.

### Layer 5: tokens

A tokenizer is a function from text to a sequence of ids from a fixed vocabulary. The dominant family is BPE:

1. Start with the set of all bytes (or characters).
2. Count adjacent pairs in the training corpus (inside pre-segmented words).
3. Merge the most frequent pair into a new token.
4. Repeat k times.

SLP3's toy corpus `set new new renew reset renew` gives `new ×2`, `renew ×2`, `set ×1`, `reset ×1`. The pair `n e` appears 4 times (twice in `new`, twice in `renew`), so it is merged to `ne`. Then `ne w` appears 4 times and becomes `new`. The vocabulary grows by one token per merge; real tokenizers do tens of thousands of merges.

The result is a model that never sees a word it has never seen: unknown words get split into pieces. The cost is that the model never sees letters either.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four strings and their tokens in OpenAI's cl100k_base. strawberry becomes str, aw, berry. hello with two leading spaces becomes one space and hello. Japanese becomes two characters and two partial-byte tokens. don't becomes don and 't.">
<defs><marker id="r296ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The model sees tokens, not letters</text>
<text class="mono s" x="20" y="68">strawberry</text>
<path class="ln" d="M120,63 H150" marker-end="url(#r296ea)"/>
<rect class="bx" x="156" y="46" width="52" height="30" rx="4"/><text class="mono s" x="182" y="66" text-anchor="middle">str</text>
<rect class="bx" x="212" y="46" width="44" height="30" rx="4"/><text class="mono s" x="234" y="66" text-anchor="middle">aw</text>
<rect class="bx" x="260" y="46" width="62" height="30" rx="4"/><text class="mono s" x="291" y="66" text-anchor="middle">berry</text>
<text class="s m" x="330" y="66">496 675 15717</text>
<text class="mono s" x="20" y="128">  hello</text>
<path class="ln" d="M120,123 H150" marker-end="url(#r296ea)"/>
<rect class="bx" x="156" y="106" width="34" height="30" rx="4"/><text class="mono s" x="173" y="126" text-anchor="middle">·</text>
<rect class="bx" x="194" y="106" width="70" height="30" rx="4"/><text class="mono s" x="229" y="126" text-anchor="middle"> hello</text>
<text class="s m" x="330" y="126">220 24748</text>
<text class="mono s" x="20" y="188">日本語</text>
<path class="ln" d="M120,183 H150" marker-end="url(#r296ea)"/>
<rect class="bx" x="156" y="166" width="40" height="30" rx="4"/><text class="mono s" x="176" y="186" text-anchor="middle">日</text>
<rect class="bx" x="200" y="166" width="40" height="30" rx="4"/><text class="mono s" x="220" y="186" text-anchor="middle">本</text>
<rect class="bxw" x="244" y="166" width="40" height="30" rx="4"/><text class="mono s" x="264" y="186" text-anchor="middle">�</text>
<rect class="bxw" x="288" y="166" width="40" height="30" rx="4"/><text class="mono s" x="308" y="186" text-anchor="middle">�</text>
<text class="s m" x="340" y="186">2 chars + 2 byte pieces</text>
<text class="mono s" x="20" y="248">don't</text>
<path class="ln" d="M120,243 H150" marker-end="url(#r296ea)"/>
<rect class="bx" x="156" y="226" width="50" height="30" rx="4"/><text class="mono s" x="181" y="246" text-anchor="middle">don</text>
<rect class="bx" x="210" y="226" width="40" height="30" rx="4"/><text class="mono s" x="230" y="246" text-anchor="middle">'t</text>
<text class="s m" x="330" y="246">15357 956</text>
<text class="s m" x="20" y="284">cl100k_base, the GPT-3.5/GPT-4 tokenizer. A leading space is part of the token.</text>
</svg>
<figcaption>Tokenization hides letters: there is no "r" token inside "strawberry", and unusual text falls back to partial bytes.</figcaption>
</figure>

Two practical consequences:

- **Letter-level tasks get harder.** If `strawberry` is three tokens, a model asked how many r's it has must reason about the spelling inside tokens it never sees as letters. Tokenization choices show up in spelling, rhyming and counting errors.
- **Multilingual text pays extra.** A tokenizer trained mostly on English spends several tokens on one Japanese or Hindi word, so the same sentence costs more context and gets fewer parameters per unit of meaning.

## Layer 6: from strings to meaning

Even with a perfect tokenizer, a token sequence is just symbols. The last gap is meaning, and it has two parts.

**Ambiguity.** A string has many interpretations: `bank`, `bat`, `I saw the man with the telescope`. Humans pick one using context and the world. Models learn a distribution over interpretations from data, and when the distribution is flat they guess fluently.

**Grounding.** Harnad's dictionary argument: a symbol defined only by other symbols never touches anything. A model trained on text gets co-occurrence, not the objects the text is about. Whether that is enough for "understanding" is a live debate (Searle says no; Bender & Koller say meaning cannot be learned from form alone; many ML researchers argue that prediction from rich enough context induces a usable model of the world). The engineering facts are less controversial:

- Models are trained to predict the next token, not to verify truth. Fluent wrong answers (hallucinations) are a natural failure mode, not a bug in one model.
- Retrieval, tools, citations and grounding in documents are the standard mitigations: give the model something to check against.
- Multimodal models are supposed to ground words in images, but "VLMs are blind" (Bhowmik et al., 2024, arXiv:2407.06581) shows they can fail at simple visual perception that humans do easily. Adding a modality does not automatically add grounding.

## What computers do better

The stack is not only bad news:

- **Exact matching** is trivial for a machine and hard for a human: find this byte string in a terabyte, compare two hashes, count occurrences.
- **Deterministic transformations** (normalization, casefolding, UTF-8 validation) are rules, and machines apply them perfectly once the rule is chosen.
- **Statistical regularities** are where models shine: billions of tokens of context make subword sequences, collocations and grammar predictable in a way no hand-written rule set matches.

The machine does not need to "read" the way a person does to be useful. It needs the conventions to be explicit, the edge cases handled, and the last layer (meaning) approximated well enough for the task.

## Numbers worth remembering

- UTF-8 is 1–4 bytes per code point; ASCII is a subset.
- `café`: 4 code points, 5 bytes in NFC, 6 bytes in NFD ("cafe" + U+0301).
- Family emoji: 7 code points, 25 bytes, 1 glyph.
- `"ß".casefold()` → `"ss"`; `"İ".lower()` → 2 code points.
- BPE vocabularies in practice: 50k, 100k, 200k tokens.
- `strawberry` → `str` `aw` `berry` (cl100k_base).
- Heaps' law: vocabulary keeps growing with corpus size (β ≈ 0.44–0.56).

## Sources

- Unicode Standard, technical introduction: https://www.unicode.org/standard/principles.html
- RFC 3629 (UTF-8): https://www.rfc-editor.org/rfc/rfc3629
- UAX #15 (Normalization Forms): https://www.unicode.org/reports/tr15/
- UAX #29 (Text Segmentation): https://www.unicode.org/reports/tr29/
- UTS #39 (Unicode Security Mechanisms): https://www.unicode.org/reports/tr39/
- Python Unicode HOWTO: https://docs.python.org/3/howto/unicode.html
- Jurafsky & Martin, SLP3 ch. 2: https://web.stanford.edu/~jurafsky/slp3/2.pdf
- Hugging Face tokenizer summary: https://huggingface.co/docs/transformers/en/tokenizer_summary
- Sennrich et al., BPE: https://arxiv.org/abs/1508.07909
- Kudo, Unigram LM: https://arxiv.org/abs/1804.10959
- Kudo & Richardson, SentencePiece: https://arxiv.org/abs/1808.06226
- Harnad, The Symbol Grounding Problem: https://arxiv.org/abs/cs/9906002
- Bender & Koller, Climbing towards NLU: https://aclanthology.org/2020.acl-main.463/
- Chinese room: https://en.wikipedia.org/wiki/Chinese_room
- Symbol grounding problem: https://en.wikipedia.org/wiki/Symbol_grounding_problem
- Word-sense disambiguation: https://en.wikipedia.org/wiki/Word-sense_disambiguation
- Homoglyph: https://en.wikipedia.org/wiki/Homoglyph
- Glitch token: https://en.wikipedia.org/wiki/Glitch_token
- Zipf's law: https://en.wikipedia.org/wiki/Zipf%27s_law
- "VLMs are blind": https://arxiv.org/abs/2407.06581
- Hallucination survey: https://arxiv.org/abs/2202.03629
- "Tokenization Is More Than Compression": https://arxiv.org/abs/2402.18376
