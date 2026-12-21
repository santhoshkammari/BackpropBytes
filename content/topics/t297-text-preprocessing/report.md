# 297 — Text preprocessing

**Part:** 08 NLP & Applications > Text Pipeline: Raw Text to Tokens
**Status:** done
**Started:** 2026-12-22
**Method:** same-section long read → primary sources → local library checks → notes → report

## Scope

Text preprocessing is everything that happens between raw bytes and the tokens a model
consumes: normalization, tokenization, stop-word filtering, stemming, lemmatization and
domain cleanup. This note covers those decisions and the cost of each one. It does not
cover feature weighting (bag of words, TF-IDF); the long read in this section,
[Text Pipeline: From Raw Text to Features](../../book/ch11/01-text-pipeline-from-raw-text-to-features.md),
covers that part.

The one-line version: **preprocessing is part of the model's interface, not a separate
chore.** Whatever you remove or rewrite here is information the model will never see.

## The mise en place: text normalization

Normalization is the set of rewrites that make two strings that mean the same thing
*compare* the same. It happens before tokenization, because tokenizers make boundary
decisions on characters.

### Unicode normalization

Text that looks identical on screen can be stored as different code-point sequences. The
Unicode Standard defines two kinds of equivalence (UAX #15, <https://unicode.org/reports/tr15/>):

- **Canonical equivalence**: `é` as one code point (U+00E9) versus `e` + combining acute
  (U+0065 U+0301). Same abstract character, same rendering.
- **Compatibility equivalence**: `ﬁ` versus `fi`, `①` versus `1`, fullwidth `Ａ` versus
  `A`, `㎏` versus `kg`. Same meaning in most contexts, but not the same character.

Four forms come out of that:

| Form | Name | What it does |
| --- | --- | --- |
| NFD | canonical decomposition | `é` → `e` + accent |
| NFC | canonical composition | `e` + accent → `é` |
| NFKD | compatibility decomposition | `ﬁ` → `f` + `i`, `①` → `1` |
| NFKC | compatibility composition | the above, then compose |

Checked locally with Python's `unicodedata`: `"café"` and `"cafe\u0301"` have lengths 4 and
5 and compare `False`; after NFC both are length 4 and compare `True`. `NFKC("ﬁle")` is
`"file"`, `NFKC("Ａ")` is `"A"`, `NFKC("①")` is `"1"`, `NFKC("㎏")` is `"kg"`.

NFKC is the usual choice for search and classic NLP because it folds visually equivalent
junk into one form. It is also **lossy**: UAX #15 warns that NFKC and NFKD erase formatting
distinctions and must not be applied blindly. Superscripts, ligatures and mathematical
symbols can carry meaning. Normalize deliberately, and keep the raw text.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Left: two encodings of café. One is c a f e plus a combining acute, five code points; the other is c a f é, four code points. They compare unequal until NFC turns both into the same four code points. Right: NFKC folds the fi ligature to f i, circled one to 1, fullwidth A to A, and the kilogram symbol to k g.">
<defs><marker id="t297n1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t297n2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">NFC: one é, two encodings</text>
<text class="h" x="260" y="24">NFKC: fold compatibility</text>
<line class="gr" x1="244" y1="8" x2="244" y2="232"/>
<text class="mono" x="20" y="58">s1</text>
<rect class="bx" x="44" y="40" width="30" height="28" rx="4"/><text class="mono" x="59" y="59" text-anchor="middle">c</text>
<rect class="bx" x="76" y="40" width="30" height="28" rx="4"/><text class="mono" x="91" y="59" text-anchor="middle">a</text>
<rect class="bx" x="108" y="40" width="30" height="28" rx="4"/><text class="mono" x="123" y="59" text-anchor="middle">f</text>
<rect class="bx" x="140" y="40" width="30" height="28" rx="4"/><text class="mono" x="155" y="59" text-anchor="middle">e</text>
<rect class="bxw" x="172" y="40" width="30" height="28" rx="4"/><text class="mono" x="187" y="59" text-anchor="middle">´</text>
<text class="s m" x="210" y="58">len 5</text>
<text class="mono" x="20" y="106">s2</text>
<rect class="bx" x="44" y="88" width="30" height="28" rx="4"/><text class="mono" x="59" y="107" text-anchor="middle">c</text>
<rect class="bx" x="76" y="88" width="30" height="28" rx="4"/><text class="mono" x="91" y="107" text-anchor="middle">a</text>
<rect class="bx" x="108" y="88" width="30" height="28" rx="4"/><text class="mono" x="123" y="107" text-anchor="middle">f</text>
<rect class="bxa" x="140" y="88" width="30" height="28" rx="4"/><text class="mono" x="155" y="107" text-anchor="middle">é</text>
<text class="s m" x="210" y="106">len 4</text>
<text class="s wa" x="20" y="134">s1 == s2 is False before</text>
<path class="lo" d="M120,140 V162" marker-end="url(#t297n2)"/>
<text class="s ok" x="130" y="156">NFC</text>
<rect class="bxo" x="44" y="170" width="30" height="28" rx="4"/><text class="mono" x="59" y="189" text-anchor="middle">c</text>
<rect class="bxo" x="76" y="170" width="30" height="28" rx="4"/><text class="mono" x="91" y="189" text-anchor="middle">a</text>
<rect class="bxo" x="108" y="170" width="30" height="28" rx="4"/><text class="mono" x="123" y="189" text-anchor="middle">f</text>
<rect class="bxo" x="140" y="170" width="30" height="28" rx="4"/><text class="mono" x="155" y="189" text-anchor="middle">é</text>
<text class="s ok" x="180" y="189">True after</text>
<rect class="bx" x="258" y="40" width="36" height="28" rx="4"/><text class="mono" x="276" y="59" text-anchor="middle">ﬁ</text>
<path class="ln" d="M298,54 H326" marker-end="url(#t297n1)"/>
<rect class="bxo" x="330" y="40" width="46" height="28" rx="4"/><text class="mono" x="353" y="59" text-anchor="middle">fi</text>
<text class="s m" x="384" y="58">ligature</text>
<rect class="bx" x="258" y="80" width="36" height="28" rx="4"/><text class="mono" x="276" y="99" text-anchor="middle">①</text>
<path class="ln" d="M298,94 H326" marker-end="url(#t297n1)"/>
<rect class="bxo" x="330" y="80" width="46" height="28" rx="4"/><text class="mono" x="353" y="99" text-anchor="middle">1</text>
<text class="s m" x="384" y="98">circled</text>
<rect class="bx" x="258" y="120" width="36" height="28" rx="4"/><text class="mono" x="276" y="139" text-anchor="middle">Ａ</text>
<path class="ln" d="M298,134 H326" marker-end="url(#t297n1)"/>
<rect class="bxo" x="330" y="120" width="46" height="28" rx="4"/><text class="mono" x="353" y="139" text-anchor="middle">A</text>
<text class="s m" x="384" y="138">fullwidth</text>
<rect class="bx" x="258" y="160" width="36" height="28" rx="4"/><text class="mono" x="276" y="179" text-anchor="middle">㎏</text>
<path class="ln" d="M298,174 H326" marker-end="url(#t297n1)"/>
<rect class="bxo" x="330" y="160" width="46" height="28" rx="4"/><text class="mono" x="353" y="179" text-anchor="middle">kg</text>
<text class="s m" x="384" y="178">unit</text>
<text class="s wa" x="20" y="230">NFKC is lossy: it erases formatting distinctions (UAX #15).</text>
<text class="s m" x="20" y="252">Normalize once, early, and record which form you chose.</text>
</svg>
<figcaption>NFC only changes how one character is encoded. NFKC also changes characters that are merely compatible, which is why it can lose meaning.</figcaption>
</figure>

### Case, accents, punctuation and the rest

Lowercasing collapses `Buy`, `BUY` and `buy` into one token. That is right for bag-of-words
and search, and wrong for named-entity recognition, where capitalization is a feature.
BERT's `BertTokenizer` exposes exactly this switch: `do_lower_case=True` by default, and
`strip_accents` is tied to lowercasing "as in the original BERT"
(<https://huggingface.co/docs/transformers/model_doc/bert>).

Lowercasing is not as simple as `s.lower()`:

- `"I".lower()` is `"i"` in Python, but Turkish wants dotless `ı`, and `"İ".lower()` becomes
  two code points (`i` + combining dot). Unicode's SpecialCasing.txt lists the Turkish and
  Azeri rules (<https://www.unicode.org/Public/UCD/latest/ucd/SpecialCasing.txt>).
- `"ß".lower()` stays `ß`, while `"ß".casefold()` is `"ss"`. Case folding is the
  comparison-oriented operation; lowercasing is the display-oriented one.
- Some scripts have no case at all. Applying English casing rules to them is a no-op at
  best and a corruption at worst.

Other common normalizations, each with a task-dependent answer:

- **Accents**: strip for search (people type `resume` for `résumé`), keep for language models
  and any task where the accent is the word.
- **Punctuation**: keep for sentiment (`!!!`) and code; drop for topic classification.
- **Numbers**: keep for finance, mask as `<NUM>` for topic models, drop for style tasks.
- **HTML**: `html.unescape` decodes `&amp;`, `&eacute;`, `&#x27;` and friends
  (<https://docs.python.org/3/library/html.html>); strip tags separately.
- **Invisible characters**: zero-width space U+200B, BOM U+FEFF and soft hyphen U+00AD are
  real characters that break matching. Remove or normalize them explicitly.
- **Whitespace**: collapse runs, normalize non-breaking spaces, decide about newlines.
- **URLs, emails, handles**: mask as `<URL>`, `<EMAIL>`, `<USER>` or keep, depending on the
  task.

### Normalization and stemming: two different collapses

Both reduce vocabulary size, but they answer different questions:

- **Normalization** asks: *is this the same string?* It fixes encoding, case, width and
  invisible characters. `"café"` and `"cafe\u0301"` become identical.
- **Stemming** asks: *is this the same word family?* It fixes morphology. `buying` and `buys`
  become `buy`, even though they were never the same string.

Normalize first. Stemming a non-normalized string means the same word can be stemmed twice
into different results. And do not stem before a model that expects raw words (see below).

## Stemming: the meat cleaver

Stemming chops suffixes with rules until what remains looks like a root. There is no
dictionary and no grammar: it is string surgery. The classic is the **Porter stemmer**,
published by Martin Porter in 1980 (*Program* 14(3):130–137,
<https://doi.org/10.1108/eb046814>). Porter's algorithm applies a cascade of suffix rules,
each guarded by a measure of the stem (roughly, how many vowel-consonant sequences remain).
The current recommended English version is **Porter2**, also called the Snowball English
stemmer (<https://snowballstem.org/algorithms/>).

Checked locally with NLTK 3.9.2's `PorterStemmer`:

| Word | Porter stem | What happened |
| --- | --- | --- |
| buying | buy | correct |
| buys | buy | correct |
| bought | bought | irregular verb missed |
| university | univers | over-stemmed |
| universal | univers | merged with university |
| alumnus | alumnu | mangled |
| alumni | alumni | Latin plural not merged |

Two failure modes have names:

- **Over-stemming**: two words with different meanings collapse to one stem
  (`university` and `universal` → `univers`).
- **Under-stemming**: two forms of one word fail to collapse (`alumnus` and `alumni`).

Porter2 fixes some of this (`alumnus` stays `alumnus`, `generously` → `generous` where
Porter gives `gener`), but the fundamental tradeoff remains: rules are fast and language
specific, and they do not know what words mean.

Stemming is the right tool when the downstream model only counts words: inverted indexes,
bag-of-words classifiers, topic models. It is the wrong tool before a transformer, whose
subword tokenizer already handles morphology, and it is dangerous in domains where
`operating` and `operation` must stay distinct (medicine, law).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Left: a stemmer maps buying and buys to buy, but maps university and universal both to univers (over-stemming), and keeps alumnus and alumni apart (under-stemming). Right: a lemmatizer with part of speech maps better as an adjective to good, mice as a noun to mouse, operating as a verb to operate, saw as a verb to saw, and studies as a noun to study.">
<defs><marker id="t297s1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t297s2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">Stemmer: chop by rule</text>
<text class="h" x="250" y="22">Lemmatizer: lexicon + POS</text>
<line class="gr" x1="240" y1="8" x2="240" y2="312"/>
<rect class="bx" x="10" y="36" width="92" height="24" rx="4"/><text class="s" x="56" y="52" text-anchor="middle">buying</text>
<rect class="bxo" x="150" y="36" width="78" height="24" rx="4"/><text class="s" x="189" y="52" text-anchor="middle">buy</text>
<path class="lo" d="M102,48 H146" marker-end="url(#t297s2)"/>
<rect class="bx" x="10" y="66" width="92" height="24" rx="4"/><text class="s" x="56" y="82" text-anchor="middle">buys</text>
<rect class="bxo" x="150" y="66" width="78" height="24" rx="4"/><text class="s" x="189" y="82" text-anchor="middle">buy</text>
<path class="lo" d="M102,78 H146" marker-end="url(#t297s2)"/>
<rect class="bx" x="10" y="102" width="92" height="24" rx="4"/><text class="s" x="56" y="118" text-anchor="middle">university</text>
<rect class="bxw" x="150" y="102" width="78" height="24" rx="4"/><text class="s" x="189" y="118" text-anchor="middle">univers</text>
<path class="lw" d="M102,114 H146" marker-end="url(#t297s1)"/>
<rect class="bx" x="10" y="132" width="92" height="24" rx="4"/><text class="s" x="56" y="148" text-anchor="middle">universal</text>
<rect class="bxw" x="150" y="132" width="78" height="24" rx="4"/><text class="s" x="189" y="148" text-anchor="middle">univers</text>
<path class="lw" d="M102,144 H146" marker-end="url(#t297s1)"/>
<text class="s wa" x="10" y="174">over-stem: two meanings, one stem</text>
<rect class="bx" x="10" y="190" width="92" height="24" rx="4"/><text class="s" x="56" y="206" text-anchor="middle">alumnus</text>
<rect class="bxw" x="150" y="190" width="78" height="24" rx="4"/><text class="s" x="189" y="206" text-anchor="middle">alumnu</text>
<path class="lw" d="M102,202 H146" marker-end="url(#t297s1)"/>
<rect class="bx" x="10" y="220" width="92" height="24" rx="4"/><text class="s" x="56" y="236" text-anchor="middle">alumni</text>
<rect class="bxw" x="150" y="220" width="78" height="24" rx="4"/><text class="s" x="189" y="236" text-anchor="middle">alumni</text>
<path class="lw" d="M102,232 H146" marker-end="url(#t297s1)"/>
<text class="s wa" x="10" y="262">under-stem: one family, two stems</text>
<text class="s ok" x="10" y="288">fast, no dictionary, language-specific rules</text>
<rect class="bx" x="250" y="36" width="108" height="24" rx="4"/><text class="s" x="304" y="52" text-anchor="middle">better (adj)</text>
<rect class="bxo" x="396" y="36" width="70" height="24" rx="4"/><text class="s" x="431" y="52" text-anchor="middle">good</text>
<path class="lo" d="M358,48 H392" marker-end="url(#t297s2)"/>
<rect class="bx" x="250" y="70" width="108" height="24" rx="4"/><text class="s" x="304" y="86" text-anchor="middle">mice (noun)</text>
<rect class="bxo" x="396" y="70" width="70" height="24" rx="4"/><text class="s" x="431" y="86" text-anchor="middle">mouse</text>
<path class="lo" d="M358,82 H392" marker-end="url(#t297s2)"/>
<rect class="bx" x="250" y="104" width="108" height="24" rx="4"/><text class="s" x="304" y="120" text-anchor="middle">operating (verb)</text>
<rect class="bxo" x="396" y="104" width="70" height="24" rx="4"/><text class="s" x="431" y="120" text-anchor="middle">operate</text>
<path class="lo" d="M358,116 H392" marker-end="url(#t297s2)"/>
<rect class="bx" x="250" y="138" width="108" height="24" rx="4"/><text class="s" x="304" y="154" text-anchor="middle">saw (verb)</text>
<rect class="bxw" x="396" y="138" width="70" height="24" rx="4"/><text class="s" x="431" y="154" text-anchor="middle">saw</text>
<path class="lw" d="M358,150 H392" marker-end="url(#t297s1)"/>
<text class="s m" x="250" y="176">could be "see" in context</text>
<rect class="bx" x="250" y="190" width="108" height="24" rx="4"/><text class="s" x="304" y="206" text-anchor="middle">studies (noun)</text>
<rect class="bxo" x="396" y="190" width="70" height="24" rx="4"/><text class="s" x="431" y="206" text-anchor="middle">study</text>
<path class="lo" d="M358,202 H392" marker-end="url(#t297s2)"/>
<text class="s ok" x="250" y="240">real words back</text>
<text class="s m" x="250" y="260">needs POS; ambiguous words</text>
<text class="s m" x="250" y="276">still need context</text>
<text class="s m" x="250" y="298">slower: lookup or model</text>
</svg>
<figcaption>The cleaver is fast but blind to meaning. The scalpel is slow and needs part of speech, but it returns words instead of fragments.</figcaption>
</figure>

## Lemmatization: the scalpel

Lemmatization returns the dictionary headword, or **lemma**, using a lexicon and
morphological analysis: `better` → `good`, `mice` → `mouse`, `ran` → `run`. It does not
just chop: it knows that `better` is the comparative of `good`.

The catch is part of speech. `saw` is a noun (`a saw`) and a verb, and as a verb it can be
the past of `see` or a form of `saw` (to cut). WordNet's lemmatizer, checked locally,
returns `saw` for both `pos="v"` and `pos="n"`: POS alone does not resolve it, context does.
spaCy's rule-based lemmatizer takes the coarse POS and morphology assigned by earlier
components; its trainable `EditTreeLemmatizer` learns form-to-lemma edits from annotated
data (<https://spacy.io/usage/linguistic-features>).

Checked locally with NLTK's `WordNetLemmatizer`:

| Word | POS | Lemma |
| --- | --- | --- |
| better | adjective | good |
| mice | noun | mouse |
| flies | noun | fly |
| operating | verb | operate |
| studies | noun | study |
| saw | verb | saw (ambiguous) |

Lemmatization costs more than stemming: a lookup table, a morphological analyzer, or a
tagger. It pays off when the downstream task cares about real words: entity matching,
question answering, search over inflected languages, annotation.

### Stemming or lemmatization or neither

- **Stemming**: fast, no POS, decent for search and bag-of-words. Use Porter2/Snowball for
  English, or a language-specific Snowball algorithm.
- **Lemmatization**: slower, needs POS, better for semantic matching and human-readable
  features.
- **Neither**: for BERT/GPT-style models, keep the text as the tokenizer expects it. Their
  subword vocabularies already represent `buying` as `buy` + `ing` when that helps.

## Breaking text apart: tokenization

A **token** is the atom the model reasons over. It can be a sentence, a word, a subword, a
character or a byte. The choice defines the vocabulary, the sequence length, and what the
model can ever see.

### Whitespace and regex baselines

`text.split()` is the baseline: it splits on any whitespace. It fails on punctuation
(`trip!` stays glued), contractions (`didn't` stays one token), and multi-word expressions.
A regex such as `\w+(?:'\w+)?` gives more control, but every new edge case (URLs, emails,
emoticons, currency) adds another branch. Production regex tokenizers grow to hundreds of
rules and still miss cases.

### Library word tokenizers

NLTK's `word_tokenize` uses an improved Penn Treebank tokenizer plus Punkt for sentence
splitting (<https://www.nltk.org/api/nltk.tokenize.html>). spaCy splits on whitespace, then
applies, left to right: exception rules, prefix rules, suffix rules, URL matching, and
infix rules (<https://spacy.io/usage/linguistic-features>). Its tokenization is
**non-destructive**: `doc.text` reconstructs the input exactly, so whitespace is preserved
on the tokens.

On the sentence `Dr. Smith didn't pay $3.50 for the U.S.A. trip!`, spaCy (3.8.21,
`English()`) returns 12 tokens:

```
['Dr.', 'Smith', 'did', "n't", 'pay', '$', '3.50', 'for', 'the', 'U.S.A.', 'trip', '!']
```

Compare with `split()`, which returns 9: `Dr.` and `Smith` and `didn't` and `$3.50` and
`trip!` stay glued. The library tokenizer knows that `U.S.A.` is an abbreviation, that
`didn't` is `did` + `n't`, and that `$` and `3.50` are separate.

### Sentence tokenization

Splitting text into sentences looks trivial until abbreviations arrive: `Dr. Smith went to
Washington. He arrived at 3 p.m.` has periods that do not end sentences. NLTK's
`sent_tokenize` uses **Punkt**, an unsupervised model of abbreviations and sentence
starts (Kiss and Strunk, *Computational Linguistics* 32(4), 2006,
<https://aclanthology.org/J06-4003/>). spaCy derives sentence boundaries from the
dependency parse. Neither is perfect on legal text or social media.

### Languages without spaces

The whitespace assumption is English-specific. UAX #29, the Unicode text segmentation
standard, says directly that reliable word boundaries in Thai, Lao, Chinese and Japanese
require dictionary lookup or other mechanisms
(<https://www.unicode.org/reports/tr29/>). Practical choices:

- **Chinese**: jieba builds a DAG of possible words from a prefix dictionary, finds the
  maximum-probability path with dynamic programming, and uses an HMM + Viterbi for unknown
  words (<https://github.com/fxsjy/jieba>).
- **Thai**: PyThaiNLP provides word segmentation, POS tagging and a Thai stop-word set
  (<https://github.com/pythainlp/pythainlp>).
- **Japanese**: MeCab or SentencePiece; **Korean**: spacing exists but morphology differs.
- **German**: compounds (`Donaudampfschiff`) may need compound splitting.
- **Turkish**: agglutinative, one word can be a whole English phrase; subword tokenizers
  help more than word tokenizers.

Use a tokenizer built for the language. There is no universal word tokenizer.

### Subword tokenization

Modern models rarely use words. They use subwords learned from data:

- **BPE** (byte-pair encoding): start from characters, repeatedly merge the most frequent
  adjacent pair. Sennrich, Haddow and Birch brought it to NMT in 2016
  (<https://aclanthology.org/P16-1162/>). Byte-level BPE starts from 256 bytes, so no
  unknown token is possible.
- **WordPiece**: also merges pairs, but picks the pair that maximizes the likelihood of the
  training data, not raw frequency (Schuster and Nakajima, 2012; summary at
  <https://huggingface.co/docs/transformers/tokenizer_summary>). BERT uses it.
- **Unigram**: start from many candidate subwords and remove the ones that hurt the
  likelihood least (Kudo, 2018, <https://arxiv.org/abs/1804.10959>). T5 uses it.
- **SentencePiece**: applies BPE or Unigram to raw text, escaping spaces as `▁`, so no
  language-specific pre-tokenization is needed (Kudo and Richardson,
  <https://arxiv.org/abs/1808.06226>; <https://github.com/google/sentencepiece>).

Consequences for preprocessing:

- With subwords, **stop-word removal and stemming are usually counterproductive**. The
  model was trained on the unstemmed sequence.
- Normalization still matters, but less: modern LLM tokenizers are often byte-level or
  near-lossless, so they can represent anything, including emoji and typos.
- Whitespace is information. SentencePiece encodes it; byte-level BPE encodes it as bytes.
- Tokenization is learned, not rule-based. Two models with the same text but different
  vocabularies see different atoms, and a tokenizer mismatch between training and inference
  silently degrades everything.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="One sentence, four granularities. Dr. Smith didn't pay $3.50. is 5 whitespace chunks, 8 Penn Treebank tokens, 28 characters, or a sequence of numeric ids. The PTB row splits didn't into did and n't, and $3.50. into $, 3.50 and a period.">
<text class="h" x="20" y="22">Tokenization is a choice of atom</text>
<rect class="bxa" x="20" y="34" width="300" height="30" rx="5"/>
<text class="mono" x="34" y="54">Dr. Smith didn't pay $3.50.</text>
<text class="s m" x="330" y="54">same string</text>
<text class="s m" x="20" y="88">split()</text>
<rect class="bx" x="100" y="72" width="40" height="24" rx="4"/><text class="s" x="120" y="88" text-anchor="middle">Dr.</text>
<rect class="bx" x="144" y="72" width="50" height="24" rx="4"/><text class="s" x="169" y="88" text-anchor="middle">Smith</text>
<rect class="bxw" x="198" y="72" width="56" height="24" rx="4"/><text class="s" x="226" y="88" text-anchor="middle">didn't</text>
<rect class="bx" x="258" y="72" width="38" height="24" rx="4"/><text class="s" x="277" y="88" text-anchor="middle">pay</text>
<rect class="bxw" x="300" y="72" width="62" height="24" rx="4"/><text class="s" x="331" y="88" text-anchor="middle">$3.50.</text>
<text class="s m" x="380" y="88">5</text>
<text class="s m" x="20" y="126">PTB</text>
<rect class="bx" x="100" y="110" width="34" height="24" rx="4"/><text class="s" x="117" y="126" text-anchor="middle">Dr.</text>
<rect class="bx" x="138" y="110" width="44" height="24" rx="4"/><text class="s" x="160" y="126" text-anchor="middle">Smith</text>
<rect class="bxo" x="186" y="110" width="30" height="24" rx="4"/><text class="s" x="201" y="126" text-anchor="middle">did</text>
<rect class="bxo" x="220" y="110" width="30" height="24" rx="4"/><text class="s" x="235" y="126" text-anchor="middle">n't</text>
<rect class="bx" x="254" y="110" width="34" height="24" rx="4"/><text class="s" x="271" y="126" text-anchor="middle">pay</text>
<rect class="bxo" x="292" y="110" width="20" height="24" rx="4"/><text class="s" x="302" y="126" text-anchor="middle">$</text>
<rect class="bxo" x="316" y="110" width="42" height="24" rx="4"/><text class="s" x="337" y="126" text-anchor="middle">3.50</text>
<rect class="bxo" x="362" y="110" width="20" height="24" rx="4"/><text class="s" x="372" y="126" text-anchor="middle">.</text>
<text class="s m" x="400" y="126">8</text>
<text class="s m" x="20" y="164">chars</text>
<rect class="bx" x="100" y="148" width="26" height="24" rx="4"/><text class="mono" x="113" y="164" text-anchor="middle">D</text>
<rect class="bx" x="130" y="148" width="26" height="24" rx="4"/><text class="mono" x="143" y="164" text-anchor="middle">r</text>
<rect class="bx" x="160" y="148" width="26" height="24" rx="4"/><text class="mono" x="173" y="164" text-anchor="middle">.</text>
<rect class="bx" x="190" y="148" width="26" height="24" rx="4"/><text class="mono" x="203" y="164" text-anchor="middle">S</text>
<rect class="bx" x="220" y="148" width="26" height="24" rx="4"/><text class="mono" x="233" y="164" text-anchor="middle">m</text>
<rect class="bx" x="250" y="148" width="26" height="24" rx="4"/><text class="mono" x="263" y="164" text-anchor="middle">i</text>
<rect class="bx" x="280" y="148" width="26" height="24" rx="4"/><text class="mono" x="293" y="164" text-anchor="middle">t</text>
<rect class="bx" x="310" y="148" width="26" height="24" rx="4"/><text class="mono" x="323" y="164" text-anchor="middle">h</text>
<text class="s m" x="350" y="164">… 28 in all</text>
<text class="s m" x="20" y="202">ids</text>
<rect class="bx" x="100" y="186" width="50" height="24" rx="4"/><text class="mono s" x="125" y="202" text-anchor="middle">7412</text>
<rect class="bx" x="154" y="186" width="50" height="24" rx="4"/><text class="mono s" x="179" y="202" text-anchor="middle">1012</text>
<rect class="bx" x="208" y="186" width="50" height="24" rx="4"/><text class="mono s" x="233" y="202" text-anchor="middle">1996</text>
<rect class="bx" x="262" y="186" width="50" height="24" rx="4"/><text class="mono s" x="287" y="202" text-anchor="middle">1005</text>
<rect class="bx" x="316" y="186" width="50" height="24" rx="4"/><text class="mono s" x="341" y="202" text-anchor="middle">1122</text>
<text class="s m" x="378" y="202">…</text>
<text class="s m" x="20" y="240">A model sees only the row you choose.</text>
<text class="s wa" x="20" y="262">A tokenizer mismatch between train and serve is silent.</text>
<text class="s ok" x="20" y="284">Use the tokenizer the model was trained with.</text>
</svg>
<figcaption>The same sentence can be 5 chunks, 8 tokens or 28 characters. Each granularity changes the vocabulary, the sequence length and what the model can learn.</figcaption>
</figure>

## The stop word dilemma

**Stop words** are very frequent words with little discriminating power: `the`, `is`,
`at`, `you`. Classic IR pipelines remove them to shrink the index and let rarer words
dominate counts.

The lists are bigger than people expect. Measured on this machine:

- NLTK 3.9.2 English stop words: **198** words.
- spaCy 3.8.21 English stop words: **326** words.

And they disagree. NLTK's English list contains `not`. That single entry can flip a
sentiment classifier: `this movie is not good` becomes `movie good`, and the model reads
it as positive. `to be or not to be` becomes empty.

When to remove:

- Bag-of-words / TF-IDF classifiers, topic models, inverted indexes: usually yes.
- Keyword extraction: yes, plus domain words.
- Anything that depends on negation, direction or grammar: no.

When to keep:

- Sequence models (LSTM, transformer, BERT): they were trained with stop words and use
  them for syntax and scope. Removing them after training is a distribution shift.
- Sentiment, NLI, QA, coreference: negation and function words matter.

**Domain stop words** are the third option: words that are frequent in *this* corpus but
not in general English (`court`, `plaintiff`, `patient`, `error`). Find candidates by
document frequency: words in more than 90% of documents carry little signal. But removal
is irreversible, so prefer weighting (TF-IDF, BM25) over deletion when you are unsure.

Stop-word lists are language-specific, tokenizer-specific and domain-specific. Do not
transplant an English list into a multilingual pipeline.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The negative review this movie is not good. After removing stop words this, is and not, what remains is movie good, which a bag-of-words model reads as positive. NLTK's English list has 198 words and contains not; spaCy's has 326.">
<defs><marker id="t297w1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Stop words can flip the label</text>
<rect class="bx" x="20" y="40" width="52" height="30" rx="4"/><text class="s m" x="46" y="60" text-anchor="middle">this</text>
<rect class="bxa" x="78" y="40" width="62" height="30" rx="4"/><text class="s" x="109" y="60" text-anchor="middle">movie</text>
<rect class="bx" x="146" y="40" width="38" height="30" rx="4"/><text class="s m" x="165" y="60" text-anchor="middle">is</text>
<rect class="bxw" x="190" y="40" width="46" height="30" rx="4"/><text class="s wa" x="213" y="60" text-anchor="middle">not</text>
<rect class="bxa" x="242" y="40" width="54" height="30" rx="4"/><text class="s" x="269" y="60" text-anchor="middle">good</text>
<text class="s m" x="316" y="60">label: negative</text>
<path class="lw dash" d="M28,55 H68 M152,55 H184 M196,55 H232"/>
<text class="s wa" x="20" y="92">this, is, not are on the stop list</text>
<path class="lw" d="M60,102 V128" marker-end="url(#t297w1)"/>
<text class="s m" x="72" y="120">remove stop words</text>
<rect class="bxa" x="20" y="134" width="62" height="30" rx="4"/><text class="s" x="51" y="154" text-anchor="middle">movie</text>
<rect class="bxa" x="88" y="134" width="54" height="30" rx="4"/><text class="s" x="115" y="154" text-anchor="middle">good</text>
<text class="s wa" x="156" y="154">model reads: positive</text>
<text class="s m" x="20" y="200">NLTK English list: 198 words, and it contains "not".</text>
<text class="s m" x="20" y="220">spaCy English list: 326 words, a different list.</text>
<text class="s ok" x="20" y="242">Keep negation words whenever the task cares about meaning.</text>
</svg>
<figcaption>Filtering stop words is information removal. On a bag-of-words sentiment model it can turn a negative review into a positive one.</figcaption>
</figure>

## Domain-specific cleaning: where rules change

The same raw string needs different cleaning in different products. What changes is the
contract with the downstream consumer.

### Social media

Tweets, chats and comments bring handles, hashtags, URLs, emoji, repeated characters
(`coooool`), HTML entities and missing punctuation. NLTK's `TweetTokenizer` is built for
this: `preserve_case=True` by default, and options `reduce_len`, `strip_handles`,
`match_phone_numbers` (<https://www.nltk.org/api/nltk.tokenize.casual.html>). Emoji are
content, not noise: they carry sentiment. Hashtags may need splitting (`#MachineLearning`
→ `Machine Learning`). Decide per task whether `@user` is a feature or noise.

### Clinical and legal text

- Negation is life-critical: `no history of`, `denies`, `cannot rule out`. NegEx and its
  descendants exist because naive keyword matching misses it. Never remove `no`/`not` here.
- Abbreviations are dense and ambiguous (`MS`, `MI`, `pt`), and section headers
  (`HISTORY OF PRESENT ILLNESS:`) are structure, not content.
- PHI (names, dates, MRNs) must be removed or replaced *before* anything leaves the machine.
- Legal text has citations, section numbers and defined terms that must survive
  tokenization. `§ 12(b)(1)` is one meaningful unit.

### Code and logs

- Case matters (`Foo` and `foo` differ), so never lowercase identifiers blindly.
- Split identifiers on `_`, `-`, `.` and camelCase boundaries, but keep the original too.
- Do not stem or remove stop words: `if`, `for`, `in` are keywords.
- Preserve whitespace where it is syntax (Python) and stack traces where it is structure.

### OCR and PDF output

- Ligatures (`ﬁ`, `ﬂ`) and fullwidth forms: NFKC fixes many.
- Hyphenation across line breaks: `prepro-\ncessing` should become `preprocessing`, not
  `prepro cessing`. This needs a dictionary check, not a blind delete.
- Running headers, footers and page numbers repeat on every page and pollute counts.
- U+FFFD (replacement character) marks failed decoding; find the cause, do not just drop it.
- Reading order in multi-column PDFs is a layout problem before it is a text problem.

### Multilingual

- Do not lowercase scripts without case, and do not apply English casing to Turkish:
  `I` lowercases to `ı` in Turkish, and `İ` to `i`.
- Chinese/Japanese/Thai need language-specific segmentation (see above).
- Arabic and Hebrew are right-to-left and often diacritized; strip diacritics only if your
  task does not need them.
- Hindi and other Indic scripts have complex grapheme clusters: split on graphemes, not
  code points, when counting characters (UAX #29).

### Cleaning must match the consumer

- **Search / classic ML**: aggressive normalization, stemming, stop words.
- **Transformer**: light normalization, the model's own tokenizer, keep stop words and case.
- **LLM prompt / RAG**: keep text as close to natural as possible; chunk by tokens, not words.
- **Code**: preserve syntax and case; split identifiers only as an extra view.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Raw text feeds four consumers. Search and bag-of-words use NFKC, casefolding, stemming and stop words. Transformers use light normalization and the model tokenizer. LLM and RAG keep raw text and chunk by tokens. Code keeps case and splits identifiers.">
<defs><marker id="t297d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="180" y="16" width="120" height="32" rx="5"/>
<text x="240" y="37" text-anchor="middle">raw text</text>
<path class="ln" d="M240,48 V70"/>
<path class="ln" d="M72,70 H372"/>
<path class="ln" d="M72,70 V90" marker-end="url(#t297d1)"/>
<path class="ln" d="M172,70 V90" marker-end="url(#t297d1)"/>
<path class="ln" d="M272,70 V90" marker-end="url(#t297d1)"/>
<path class="ln" d="M372,70 V90" marker-end="url(#t297d1)"/>
<rect class="bx" x="22" y="96" width="100" height="66" rx="5"/>
<text class="h" x="72" y="116" text-anchor="middle">search</text>
<text class="s m" x="72" y="134" text-anchor="middle">NFKC, casefold</text>
<text class="s m" x="72" y="150" text-anchor="middle">stem, stop words</text>
<rect class="bx" x="122" y="96" width="100" height="66" rx="5"/>
<text class="h" x="172" y="116" text-anchor="middle">transformer</text>
<text class="s m" x="172" y="134" text-anchor="middle">light normalize</text>
<text class="s m" x="172" y="150" text-anchor="middle">model tokenizer</text>
<rect class="bx" x="222" y="96" width="100" height="66" rx="5"/>
<text class="h" x="272" y="116" text-anchor="middle">LLM / RAG</text>
<text class="s m" x="272" y="134" text-anchor="middle">keep raw text</text>
<text class="s m" x="272" y="150" text-anchor="middle">chunk by tokens</text>
<rect class="bx" x="322" y="96" width="100" height="66" rx="5"/>
<text class="h" x="372" y="116" text-anchor="middle">code</text>
<text class="s m" x="372" y="134" text-anchor="middle">keep case</text>
<text class="s m" x="372" y="150" text-anchor="middle">split identifiers</text>
<text class="s m" x="72" y="184" text-anchor="middle">aggressive</text>
<text class="s m" x="172" y="184" text-anchor="middle">keep order</text>
<text class="s m" x="272" y="184" text-anchor="middle">no stemming</text>
<text class="s m" x="372" y="184" text-anchor="middle">no lowercasing</text>
<text class="s wa" x="20" y="220">There is no universal cleaning function.</text>
<text class="s ok" x="20" y="242">Write the cleaning to match the consumer, and test it on real slices.</text>
</svg>
<figcaption>The same document is cleaned differently for search, a transformer, an LLM prompt and code. The consumer decides the rules.</figcaption>
</figure>

## A practical recipe

1. **Keep the raw text.** Store it, and store which transforms ran (versioned function,
   not a boolean).
2. **Normalize once**: decode correctly, NFKC (or NFC) deliberately, remove invisible
   characters, collapse whitespace.
3. **Tokenize for the consumer**: language-specific word tokenizer for classic ML, the
   model's own tokenizer for transformers, sentence splitter for long documents.
4. **Only then collapse**: stop words and stemming for count-based models; nothing for
   pretrained transformers.
5. **Measure on a real slice.** Compare a small labeled sample before and after. If the
   score does not move, you probably did not need the step.
6. **Never patch the output to fix the pipeline.** Fix the source rule.

## Sources

- UAX #15, Unicode Normalization Forms: <https://unicode.org/reports/tr15/> (read)
- UAX #29, Unicode Text Segmentation: <https://www.unicode.org/reports/tr29/> (read)
- Unicode SpecialCasing.txt: <https://www.unicode.org/Public/UCD/latest/ucd/SpecialCasing.txt> (read)
- Porter, M.F. 1980, An algorithm for suffix stripping, *Program* 14(3):130–137: <https://doi.org/10.1108/eb046814> (paper page)
- Snowball stemming algorithms: <https://snowballstem.org/algorithms/> (read)
- NLTK `nltk.tokenize`: <https://www.nltk.org/api/nltk.tokenize.html> (read)
- NLTK `nltk.tokenize.casual` (TweetTokenizer): <https://www.nltk.org/api/nltk.tokenize.casual.html> (read)
- NLTK stem howto: <https://www.nltk.org/howto/stem.html> (read)
- NLTK book chapter 3, Processing Raw Text: <https://www.nltk.org/book/ch03.html> (read)
- spaCy linguistic features (tokenization, lemmatization, stop words): <https://spacy.io/usage/linguistic-features> (read)
- HuggingFace tokenizer summary: <https://huggingface.co/docs/transformers/tokenizer_summary> (read)
- HuggingFace BERT tokenizer docs: <https://huggingface.co/docs/transformers/model_doc/bert> (read)
- BERT: <https://arxiv.org/abs/1810.04805> (abstract)
- Sennrich et al. 2016, BPE for NMT: <https://aclanthology.org/P16-1162/> (read)
- Kudo 2018, Subword Regularization (Unigram): <https://arxiv.org/abs/1804.10959> (abstract)
- SentencePiece: <https://github.com/google/sentencepiece> (read)
- Kiss and Strunk 2006, Punkt: <https://aclanthology.org/J06-4003/> (read)
- jieba Chinese segmentation: <https://github.com/fxsjy/jieba> (read)
- PyThaiNLP: <https://github.com/pythainlp/pythainlp> (read)
- Python `html` module: <https://docs.python.org/3/library/html.html> (read)

Local checks (this machine, 2026-12-22): `unicodedata` NFC/NFKC examples with Python
3.10.12; Porter and Snowball stems, WordNet lemmas and English stop-word count with NLTK
3.9.2; tokenizer output and English stop-word count with spaCy 3.8.21.
