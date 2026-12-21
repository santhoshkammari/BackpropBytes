# Text Pipeline: From Raw Text to Features

*Classical pipeline · BoW · TF-IDF · Preprocessing decisions*

## Idea

A model reads numbers, not words. This section shows the classic pipeline that cleans raw text and turns it into count and TF-IDF vectors, using a small spam filter as the example.

## Picture

```mermaid
flowchart LR
    accTitle: Text Pipeline: From Raw Text to Features
    accDescr: Flowchart: Raw email text; Normalize lowercase, NFKC; Tokenize words and punctuation; Stop words remove or keep; Stem or lemmatize; Bag of Words word counts; ...
  A["Raw email text"] --> B["Normalize<br/>lowercase, NFKC"]
  B --> C["Tokenize<br/>words and punctuation"]
  C --> D["Stop words<br/>remove or keep"]
  D --> E["Stem or lemmatize"]
  E --> F["Bag of Words<br/>word counts"]
  F --> G["TF-IDF weights<br/>plus n-grams"]
  G --> H["Classifier<br/>logistic regression"]
  H --> I["SPAM or HAM"]
```

A sentiment model that labels "not good" as positive never got clean input. Text preprocessing does boring work that makes downstream pipeline work. Skip it, model fails on real data.

**Text pipelines** turn raw, messy language into numerical vectors a machine learning model can process. Core pieces — tokenization, normalization, stop word removal, stemming, bag-of-words, TF-IDF — came from 1970s information retrieval research and still power many production systems.

## Why Computers Can't Read

Build tiny spam filter. Start with five emails:

*Email 1:* "Buy cheap pills now!!!" *Email 2:* "Meeting at 3pm tomorrow" *Email 3:* "You won FREE tickets — claim NOW" *Email 4:* "Can you review the quarterly report?" *Email 5:* "DISCOUNT pills!! Buy buy buy"

Spam looks obvious to us. Emails 1, 3, 5 shout with caps, exclamation marks, words like "free" and "buy". Machine learning model has no eyes. It needs numbers: vectors to multiply, distances to compute, gradients to follow. Core idea: function takes array of floats in, array of floats out.

How get from "Buy cheap pills now!!!" to array of floats? Text pipeline does that. Think **mise en place**: prep before cooking. Wash vegetables, dice onions, measure spices. Skip prep, meal falls apart. Raw text = unprepped ingredients. Text pipeline = cuts, washes, measurements that make text usable for model.

Spam filter stays running example. We reuse these five emails as pipeline grows.

## The Mise en Place: Text Normalization

First problem: mess. Email 1 says "Buy". Email 5 says "buy" and "BUY". Email 3 screams "FREE" and "NOW". Raw string comparison treats "Buy", "buy", and "BUY" as different tokens. Vocabulary triples for no gain. Collapse variation first.

This is **text normalization**: transformations that reduce surface variation so words with same meaning get treated same way.

### Lowercasing

**Lowercasing** is common first step. Convert everything to lowercase, so "Buy", "BUY", and "buy" all become "buy". For spam filter, clear win. Same intent, same token.

But lowercasing destroys signal. "US" becomes "us". "Apple" becomes "apple". In named entity recognition, casing may be only clue separating proper noun from common noun. Rule: lowercase for bag-of-words and search. Keep case for models like BERT, trained on cased text and using capitalization as feature.

### Unicode Normalization

Two strings can look identical on screen and still fail equality check. Culprit: **Unicode normalization**.

Character "é" can be stored two ways in Unicode. One code point — U+00E9, "latin small letter e with acute." Or two code points — U+0065 (plain "e") plus U+0301 (combining acute accent). Screen shows same pixels. Memory stores different byte sequences. String equality returns `False`.

```python
import unicodedata

s1 = "café"                      # é as single code point
s2 = "cafe\u0301"                # e + combining accent

print(s1 == s2)                  # False — same pixels, different bytes
print(len(s1), len(s2))          # 4, 5 — even the lengths differ

# NFC normalization: compose into single code points
s1_nfc = unicodedata.normalize("NFC", s1)
s2_nfc = unicodedata.normalize("NFC", s2)
print(s1_nfc == s2_nfc)          # True — now they match
```

**NFC** means Canonical Decomposition followed by Canonical Composition. It recomposes decomposed characters into single-codepoint form. **NFKC** goes further: flattens compatibility characters like fullwidth letters ("ａ" → "a") and ligatures ("ﬀ" → "ff"). For NLP pipelines, NFKC is usually safest. Normalize early. Takes microseconds. Prevents silent bugs.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="The string cafe with an accent stored two ways: one code point U+00E9, or e plus combining accent U+0301. Lengths 4 and 5, so equality is False. After NFC both become the same 4 code points and equality is True."><title>The string cafe with an accent stored two ways: one code point U+00E9, or e plus combining accent U+0301. Lengths 4 and 5, so equality is False. After NFC both become the same 4 code points and equality is True.</title><desc>One é can be one code point or two. NFC turns both forms into the same code points, so the strings compare equal.</desc>
<defs><marker id="b1101a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Same pixels, different code points</text>
<text class="mono" x="20" y="62">s1</text>
<rect class="bx" x="60" y="40" width="36.4" height="34" rx="4"/>
<text class="mono" x="78.2" y="62.0" text-anchor="middle">c</text>
<rect class="bx" x="102.4" y="40" width="36.4" height="34" rx="4"/>
<text class="mono" x="120.6" y="62.0" text-anchor="middle">a</text>
<rect class="bx" x="144.8" y="40" width="36.4" height="34" rx="4"/>
<text class="mono" x="163.0" y="62.0" text-anchor="middle">f</text>
<rect class="bxa" x="187.2" y="40" width="36.4" height="34" rx="4"/>
<text class="mono" x="205.4" y="62.0" text-anchor="middle">é</text>
<text class="s m" x="205" y="90" text-anchor="middle">U+00E9</text>
<text class="s m" x="330" y="62">len 4</text>
<text class="mono" x="20" y="130">s2</text>
<rect class="bx" x="60" y="108" width="36.4" height="34" rx="4"/>
<text class="mono" x="78.2" y="130.0" text-anchor="middle">c</text>
<rect class="bx" x="102.4" y="108" width="36.4" height="34" rx="4"/>
<text class="mono" x="120.6" y="130.0" text-anchor="middle">a</text>
<rect class="bx" x="144.8" y="108" width="36.4" height="34" rx="4"/>
<text class="mono" x="163.0" y="130.0" text-anchor="middle">f</text>
<rect class="bxw" x="187.2" y="108" width="36.4" height="34" rx="4"/>
<text class="mono" x="205.4" y="130.0" text-anchor="middle">e</text>
<rect class="bxw" x="229.6" y="108" width="36.4" height="34" rx="4"/>
<text class="mono" x="247.8" y="130.0" text-anchor="middle">´</text>
<text class="s m" x="198" y="158" text-anchor="middle">U+0065</text>
<text class="s m" x="256" y="158" text-anchor="middle">U+0301</text>
<text class="s m" x="330" y="130">len 5</text>
<text class="s wa" x="20" y="184">s1 == s2 → False: the bytes differ</text>
<rect class="bxa" x="20" y="204" width="150" height="34" rx="5"/>
<text x="95" y="226" text-anchor="middle">NFC compose</text>
<path class="la" d="M170,221 H228" marker-end="url(#b1101a)"/>
<rect class="bxo" x="232" y="204" width="36.4" height="34" rx="4"/>
<text class="mono" x="250.2" y="226.0" text-anchor="middle">c</text>
<rect class="bxo" x="274.4" y="204" width="36.4" height="34" rx="4"/>
<text class="mono" x="292.6" y="226.0" text-anchor="middle">a</text>
<rect class="bxo" x="316.8" y="204" width="36.4" height="34" rx="4"/>
<text class="mono" x="335.0" y="226.0" text-anchor="middle">f</text>
<rect class="bxo" x="359.2" y="204" width="36.4" height="34" rx="4"/>
<text class="mono" x="377.4" y="226.0" text-anchor="middle">é</text>
<text class="s ok" x="410" y="226">True</text>
<text class="s m" x="20" y="268">NFKC also folds fullwidth letters and ligatures</text>
</svg>
<figcaption>One é can be one code point or two. NFC turns both forms into the same code points, so the strings compare equal.</figcaption>
</figure>

### Stripping and Punctuation

Punctuation choice depends on task. In spam filter, triple exclamation marks are useful signal. In topic classification, punctuation may be noise. In sentiment analysis, "great!!!" carries more intensity than "great". Strip punctuation, lose that signal.

No universal answer. Downstream task decides. Same for numbers. In financial documents, "10,000" matters. In movie reviews, usually not. Some pipelines replace all numbers with &lt;NUM>, keeping fact that number appeared without caring which one.

*Mise en place* rule still holds. Sushi prep ≠ stew prep. What you strip, keep, transform depends on dish.

## Breaking Text Apart: Tokenization

With text normalized, next question: where does one word end and next begin? **Tokenization** splits text into pieces, and each piece is a **token**. Token may be word, subword, character, or punctuation mark. Choice defines atoms model reasons over.

Tokenize Email 3: "You won FREE tickets — claim NOW". After lowercasing: "you won free tickets — claim now". How split it?

### Whitespace Tokenization

Most naive approach: split on spaces.

```python
text = "you won free tickets — claim now"
tokens = text.split()
print(tokens)
# ['you', 'won', 'free', 'tickets', '—', 'claim', 'now']
```

Works on clean example. Messier string like `"dr. smith didn't pay $3.50 for the u.s.a. trip!"` breaks it. Period sticks to "dr." Exclamation mark sticks to "trip!" Contraction "didn't" stays one token when we may want "did" and "n't" apart. For five toy emails, whitespace split is fine. For real text, not enough.

### Regex Tokenization

Next step: define token shape with **regular expression**. Pattern `\w+` grabs sequences of word characters and strips punctuation. Pattern `\w+(?:'\w+)?` keeps contractions intact.

Advantage: control. Disadvantage: natural language has more edge cases than regex can cover. Abbreviations, URLs, email addresses, emoticons, currency symbols — each needs more pattern logic. Production regex tokenizers can grow to hundreds of lines and still fail. Bad path.

### Library Tokenizers

Libraries like spaCy and NLTK already fought this battle. Their tokenizers handle abbreviations, contractions, currency, URLs, and many other edge cases. Compare on tricky sentence:

```python
import spacy
from nltk.tokenize import word_tokenize

text = "Dr. Smith didn't pay $3.50 for the U.S.A. trip!"

# spaCy
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)
print("spaCy:", [t.text for t in doc])
# ['Dr.', 'Smith', 'did', "n't", 'pay', '$', '3.50', 'for',
#  'the', 'U.S.A.', 'trip', '!']
# NLTK
print("NLTK:", word_tokenize(text))
# ['Dr.', 'Smith', 'did', "n't", 'pay', '$', '3.50', 'for',
#  'the', 'U.S.A.', 'trip', '!']
```

Both split "didn't" into "did" + "n't", separate dollar sign, keep "U.S.A." as one token, and detach exclamation mark. NLTK's `word_tokenize` follows Penn Treebank rules refined for decades. spaCy uses rule-based system with exception lists and prefix/suffix/infix patterns.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Whitespace split of the tricky sentence gives 9 tokens with didn't, $3.50 and trip! stuck together. spaCy and NLTK give 12 tokens: did and n't, dollar sign and 3.50, trip and exclamation mark split, U.S.A. kept whole."><title>Whitespace split of the tricky sentence gives 9 tokens with didn't, $3.50 and trip! stuck together. spaCy and NLTK give 12 tokens: did and n't, dollar sign and 3.50, trip and exclamation mark split, U.S.A. kept whole.</title><desc>A space split leaves punctuation glued to words. Library tokenizers split "didn't", "$3.50" and "trip!" but keep "U.S.A." whole.</desc>
<text class="h" x="20" y="24">text.split(): 9 tokens</text>
<text class="s m" x="20" y="44">splits only on spaces</text>
<rect class="bx" x="20" y="58" width="35.6" height="28" rx="4"/>
<text class="s" x="37.8" y="76.3" text-anchor="middle">Dr.</text>
<rect class="bx" x="61.6" y="58" width="50.0" height="28" rx="4"/>
<text class="s" x="86.6" y="76.3" text-anchor="middle">Smith</text>
<rect class="bxw" x="117.6" y="58" width="57.2" height="28" rx="4"/>
<text class="s" x="146.2" y="76.3" text-anchor="middle">didn't</text>
<rect class="bx" x="180.8" y="58" width="35.6" height="28" rx="4"/>
<text class="s" x="198.6" y="76.3" text-anchor="middle">pay</text>
<rect class="bxw" x="222.4" y="58" width="50.0" height="28" rx="4"/>
<text class="s" x="247.4" y="76.3" text-anchor="middle">$3.50</text>
<rect class="bx" x="20" y="92" width="35.6" height="28" rx="4"/>
<text class="s" x="37.8" y="110.3" text-anchor="middle">for</text>
<rect class="bx" x="61.6" y="92" width="35.6" height="28" rx="4"/>
<text class="s" x="79.4" y="110.3" text-anchor="middle">the</text>
<rect class="bx" x="103.2" y="92" width="57.2" height="28" rx="4"/>
<text class="s" x="131.8" y="110.3" text-anchor="middle">U.S.A.</text>
<rect class="bxw" x="166.4" y="92" width="50.0" height="28" rx="4"/>
<text class="s" x="191.4" y="110.3" text-anchor="middle">trip!</text>
<text class="s wa" x="20" y="140">punctuation and n't stay glued on</text>
<line class="gr" x1="20" y1="152" x2="460" y2="152"/>
<text class="h" x="20" y="170">spaCy / NLTK: 12 tokens</text>
<rect class="bx" x="20" y="178" width="35.6" height="28" rx="4"/>
<text class="s" x="37.8" y="196.3" text-anchor="middle">Dr.</text>
<rect class="bx" x="61.6" y="178" width="50.0" height="28" rx="4"/>
<text class="s" x="86.6" y="196.3" text-anchor="middle">Smith</text>
<rect class="bxo" x="117.6" y="178" width="35.6" height="28" rx="4"/>
<text class="s" x="135.4" y="196.3" text-anchor="middle">did</text>
<rect class="bxo" x="159.2" y="178" width="35.6" height="28" rx="4"/>
<text class="s" x="177.0" y="196.3" text-anchor="middle">n't</text>
<rect class="bx" x="200.8" y="178" width="35.6" height="28" rx="4"/>
<text class="s" x="218.6" y="196.3" text-anchor="middle">pay</text>
<rect class="bxo" x="242.4" y="178" width="21.2" height="28" rx="4"/>
<text class="s" x="253.0" y="196.3" text-anchor="middle">$</text>
<rect class="bxo" x="269.6" y="178" width="42.8" height="28" rx="4"/>
<text class="s" x="291.0" y="196.3" text-anchor="middle">3.50</text>
<rect class="bx" x="20" y="212" width="35.6" height="28" rx="4"/>
<text class="s" x="37.8" y="230.3" text-anchor="middle">for</text>
<rect class="bx" x="61.6" y="212" width="35.6" height="28" rx="4"/>
<text class="s" x="79.4" y="230.3" text-anchor="middle">the</text>
<rect class="bx" x="103.2" y="212" width="57.2" height="28" rx="4"/>
<text class="s" x="131.8" y="230.3" text-anchor="middle">U.S.A.</text>
<rect class="bxo" x="166.4" y="212" width="42.8" height="28" rx="4"/>
<text class="s" x="187.8" y="230.3" text-anchor="middle">trip</text>
<rect class="bxo" x="215.2" y="212" width="21.2" height="28" rx="4"/>
<text class="s" x="225.8" y="230.3" text-anchor="middle">!</text>
<text class="s ok" x="20" y="262">split where the rules say; U.S.A. and Dr. kept whole</text>
</svg>
<figcaption>A space split leaves punctuation glued to words. Library tokenizers split "didn't", "$3.50" and "trip!" but keep "U.S.A." whole.</figcaption>
</figure>

Lesson: do not build your own tokenizer unless domain is so unusual existing tools fail. Even then, think twice.

### Sentence Tokenization

**Sentence tokenization** looks easy. Not easy. "Dr. Smith went to Washington. He arrived at 3 p.m." has periods that *do not* end sentences and periods that do. NLTK's `sent_tokenize` uses Punkt, an unsupervised model for abbreviations and sentence boundaries. spaCy finds sentence breaks during dependency parsing. Both handle common cases. Neither is perfect; long legal sentences still break them.

### Beyond English

Everything above assumes spaces between words. Chinese, Japanese, and Thai do not use spaces. String "我喜欢机器学习" ("I like machine learning") is continuous characters, so word boundaries need statistical model or dictionary. German packs nouns into compounds. Turkish is agglutinative, so one word can express what English needs whole phrase to say. Rule: use tokenizer built for target language. No universal tokenizer.

## The Stop Word Dilemma

Back to spam filter. After tokenization, many tokens are words like "the", "at", "you", "can" — words common in English and weak for spam detection. These are **stop words**: very frequent words with little discriminating power on their own.

NLTK ships about 179 English stop words. spaCy has about 326. Reason to remove them: they dominate counts without adding topical signal. For TF-IDF spam filter, removing "the", "at", "you" lets model focus on words like "buy", "free", "pills", "discount".

For years, I removed stop words from every pipeline. Then sentiment classifier labeled "this movie is not good" as positive. Problem: "not" was on stop word list. Remove it, "not good" becomes "good". Meaning flips.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The review this movie is not good. The stop word list removes this, is and not. What is left is movie good, which the model reads as positive."><title>The review this movie is not good. The stop word list removes this, is and not. What is left is movie good, which the model reads as positive.</title><desc>Removing stop words also removes "not", so a negative review turns into "movie good".</desc>
<defs><marker id="b1101c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Input: negative review</text>
<rect class="bx" x="20" y="44" width="53.6" height="30" rx="4"/>
<text class="m" x="46.8" y="64.0" text-anchor="middle">this</text>
<rect class="bxa" x="83.6" y="44" width="62.0" height="30" rx="4"/>
<text x="114.6" y="64.0" text-anchor="middle">movie</text>
<rect class="bx" x="155.6" y="44" width="36.8" height="30" rx="4"/>
<text class="m" x="174.0" y="64.0" text-anchor="middle">is</text>
<rect class="bxw" x="202.4" y="44" width="45.2" height="30" rx="4"/>
<text class="wa" x="225.0" y="64.0" text-anchor="middle">not</text>
<rect class="bxa" x="257.6" y="44" width="53.6" height="30" rx="4"/>
<text x="284.4" y="64.0" text-anchor="middle">good</text>
<text class="s m" x="330" y="64">label: negative</text>
<path class="lw dash" d="M28,59 H66 M163,59 H185 M210,59 H240"/>
<text class="s wa" x="20" y="98">this, is, not are on the stop list</text>
<path class="lw" d="M60,108 V144" marker-end="url(#b1101c)"/>
<text class="s m" x="72" y="130">remove stop words</text>
<rect class="bxa" x="20" y="150" width="62.0" height="30" rx="4"/>
<text x="51.0" y="170.0" text-anchor="middle">movie</text>
<rect class="bxa" x="92.0" y="150" width="53.6" height="30" rx="4"/>
<text x="118.8" y="170.0" text-anchor="middle">good</text>
<text class="s wa" x="200" y="170">model reads: positive</text>
<text class="s m" x="20" y="214">Bag of words: drop them, it helps.</text>
<text class="s m" x="20" y="234">BERT, LSTM: keep them, order matters.</text>
</svg>
<figcaption>Removing stop words also removes "not", so a negative review turns into "movie good".</figcaption>
</figure>

Phrase "to be or not to be" becomes nothing after stop word removal. Every token is stop word.

When remove them? For bag-of-words and TF-IDF counting isolated words, stop word removal usually helps. Model does not understand word order anyway, so "not" adds limited value. For topic modeling, removal keeps "the" from dominating counts. For search indexing, it shrinks index.

When keep them? For models that understand word order — LSTMs, transformers, BERT. These models were trained with stop words present. Removing them before BERT is like tearing pages out of book before reading. Model needs connector words for grammar and flow.

Third category: **domain-specific stop words**. In legal corpora, "court", "plaintiff", and "defendant" appear almost everywhere. Not standard stop words, but weak within that domain. Find them with **document frequency**: words in more than 90% of documents are candidates. Be careful. Removal is irreversible, and another task may need them later.

## Stemming: The Meat Cleaver

Spam filter has another problem. One email may say "buying", another "buy". Maybe "discounted" vs "discount". Same concept, different grammar. Model should group them.

**Stemming** is blunt method. Chop suffixes with rules until word looks like root. No dictionary. No grammar. Pure string surgery. Kitchen analogy: meat cleaver. Fast. Not precise.

Most famous stemmer: **Porter Stemmer**, designed by Martin Porter in 1980. It applies cascading rules: strip plurals ("cats" → "cat"), past tense forms ("running" → "run"), derivational suffixes ("happiness" → "happi"). **Snowball Stemmer** (Porter2) refines those rules and supports multiple languages.

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
words = ["buying", "buys", "bought", "pills", "discount",
         "discounted", "university", "universal", "flies"]

for w in words:
    print(f"  {w:>15}  →  {stemmer.stem(w)}")

#          buying  →  buy
#            buys  →  buy
#          bought  →  bought
#           pills  →  pill
#        discount  →  discount
#      discounted  →  discount
#      university  →  univers
#       universal  →  univers
#           flies  →  fli
```

Results show tradeoff. "Buying", "buys" → "buy"; good. "Discount", "discounted" → "discount"; good. But "bought" stays "bought" because irregular verbs break suffix rules. "university" and "universal" both become "univers" even though meanings differ. That is **over-stemming**. "flies" becomes "fli", not real word. "alumnus" and "alumni" also stay separate because Latin plurals do not follow English rules. That is **under-stemming**.

Stemming is fast: string manipulation only, no model loading, no dictionary lookup. Good for search engines processing millions of documents. Cost: accuracy. For spam filter, stemming is usually fine. For precision-heavy tasks, use sharper tool.

## Lemmatization: The Scalpel

If stemming is meat cleaver, **lemmatization** is scalpel. It uses dictionary or morphological analysis to return actual base form — **lemma**. "Better" becomes "good". "Ran" becomes "run". "Mice" becomes "mouse". Stemmer misses these because word knowledge matters, not suffix pattern alone.

Catch: lemmatization often needs **part of speech**. Word "saw" can be noun or verb. Without POS context, lemmatizer guesses. With POS, verb-"saw" becomes "see" while noun-"saw" stays "saw". spaCy handles this automatically by tagging POS before lemmatization. NLTK's WordNet lemmatizer needs POS passed in manually.

```python
from nltk.stem import PorterStemmer, WordNetLemmatizer
import nltk
nltk.download('wordnet', quiet=True)

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

test_words = [
    ("better",    "a"),   # adjective
    ("mice",      "n"),   # noun
    ("saw",       "v"),   # verb
    ("flies",     "n"),   # noun
    ("operating", "v"),   # verb
    ("studies",   "n"),   # noun
]

print(f"  {'Word':>12}  {'Stemmed':>12}  {'Lemmatized':>12}")
print(f"  {'─'*12}  {'─'*12}  {'─'*12}")
for word, pos in test_words:
    print(f"  {word:>12}  {stemmer.stem(word):>12}  "
          f"{lemmatizer.lemmatize(word, pos=pos):>12}")

#          Word       Stemmed    Lemmatized
#    ────────────  ────────────  ────────────
#        better        better          good
#          mice          mice         mouse
#           saw           saw           see
#         flies           fli           fly
#     operating          oper       operate
#       studies         studi         study
```

Differences are stark. Stemmer returns fragments like "oper", "studi", "fli". Lemmatizer returns real English words, but needs POS hint. "Better" → "good" requires vocabulary knowledge, not string chopping.

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="Left: a stemmer maps buying and buys to buy, but maps university and universal both to univers, and keeps alumnus and alumni apart. Right: a lemmatizer with part of speech maps better to good, mice to mouse, saw as a verb to see and saw as a noun to saw."><title>Left: a stemmer maps buying and buys to buy, but maps university and universal both to univers, and keeps alumnus and alumni apart. Right: a lemmatizer with part of speech maps better to good, mice to mouse, saw as a verb to see and saw as a noun to saw.</title><desc>The stemmer cuts strings and can merge or split the wrong words. The lemmatizer looks words up and uses the part of speech.</desc>
<defs><marker id="b1101d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1101d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">Stemmer: chop suffix</text>
<text class="h" x="260" y="22">Lemmatizer: dictionary</text>
<line class="gr" x1="248" y1="8" x2="248" y2="300"/>
<rect class="bx" x="10" y="40" width="92" height="26" rx="4"/><text class="s" x="56.0" y="57.3" text-anchor="middle">buying</text>
<rect class="bx" x="10" y="72" width="92" height="26" rx="4"/><text class="s" x="56.0" y="89.3" text-anchor="middle">buys</text>
<rect class="bxo" x="150" y="56" width="86" height="26" rx="4"/><text class="s" x="193.0" y="73.3" text-anchor="middle">buy</text>
<path class="ln" d="M102,53 L146,66" marker-end="url(#b1101d)"/>
<path class="ln" d="M102,85 L146,72" marker-end="url(#b1101d)"/>
<rect class="bx" x="10" y="116" width="92" height="26" rx="4"/><text class="s" x="56.0" y="133.3" text-anchor="middle">university</text>
<rect class="bx" x="10" y="148" width="92" height="26" rx="4"/><text class="s" x="56.0" y="165.3" text-anchor="middle">universal</text>
<rect class="bxw" x="150" y="132" width="86" height="26" rx="4"/><text class="s" x="193.0" y="149.3" text-anchor="middle">univers</text>
<path class="ln" d="M102,129 L146,142" marker-end="url(#b1101d)"/>
<path class="ln" d="M102,161 L146,148" marker-end="url(#b1101d)"/>
<text class="s wa" x="150" y="178">over-stem</text>
<rect class="bx" x="10" y="196" width="92" height="26" rx="4"/><text class="s" x="56.0" y="213.3" text-anchor="middle">alumnus</text>
<rect class="bx" x="10" y="228" width="92" height="26" rx="4"/><text class="s" x="56.0" y="245.3" text-anchor="middle">alumni</text>
<rect class="bxw" x="150" y="196" width="86" height="26" rx="4"/><text class="s" x="193.0" y="213.3" text-anchor="middle">alumnus</text>
<rect class="bxw" x="150" y="228" width="86" height="26" rx="4"/><text class="s" x="193.0" y="245.3" text-anchor="middle">alumni</text>
<path class="ln" d="M102,209 H146" marker-end="url(#b1101d)"/>
<path class="ln" d="M102,241 H146" marker-end="url(#b1101d)"/>
<text class="s wa" x="150" y="272">under-stem</text>
<text class="s m" x="10" y="294">fast, but no word knowledge</text>
<rect class="bx" x="260" y="40" width="100" height="26" rx="4"/><text class="s" x="310.0" y="57.3" text-anchor="middle">better ADJ</text>
<rect class="bxo" x="400" y="40" width="70" height="26" rx="4"/><text class="s" x="435.0" y="57.3" text-anchor="middle">good</text>
<path class="lo" d="M360,53 H396" marker-end="url(#b1101d2)"/>
<rect class="bx" x="260" y="80" width="100" height="26" rx="4"/><text class="s" x="310.0" y="97.3" text-anchor="middle">mice N</text>
<rect class="bxo" x="400" y="80" width="70" height="26" rx="4"/><text class="s" x="435.0" y="97.3" text-anchor="middle">mouse</text>
<path class="lo" d="M360,93 H396" marker-end="url(#b1101d2)"/>
<rect class="bx" x="260" y="120" width="100" height="26" rx="4"/><text class="s" x="310.0" y="137.3" text-anchor="middle">saw V</text>
<rect class="bxo" x="400" y="120" width="70" height="26" rx="4"/><text class="s" x="435.0" y="137.3" text-anchor="middle">see</text>
<path class="lo" d="M360,133 H396" marker-end="url(#b1101d2)"/>
<rect class="bx" x="260" y="160" width="100" height="26" rx="4"/><text class="s" x="310.0" y="177.3" text-anchor="middle">saw N</text>
<rect class="bxo" x="400" y="160" width="70" height="26" rx="4"/><text class="s" x="435.0" y="177.3" text-anchor="middle">saw</text>
<path class="lo" d="M360,173 H396" marker-end="url(#b1101d2)"/>
<text class="s ok" x="260" y="216">real words back</text>
<text class="s m" x="260" y="240">same "saw", other POS,</text>
<text class="s m" x="260" y="258">other lemma</text>
<text class="s m" x="260" y="294">slower, needs POS</text>
</svg>
<figcaption>The stemmer cuts strings and can merge or split the wrong words. The lemmatizer looks words up and uses the part of speech.</figcaption>
</figure>

For spam filter, either approach works; vocabulary is simple and stemming errors matter little. For medical NLP, where "operating" and "operation" may need to stay distinct, lemmatization is worth extra cost. For transformers like BERT and GPT, use neither. Their subword tokenizers like BPE and WordPiece handle morphological variation implicitly.

Now you have full text-cleaning mental model: normalization orders messy text, tokenization splits it, stop word removal drops noise when appropriate, and stemming or lemmatization collapses variants. That is *mise en place*. Result: clean list of meaningful tokens from raw text.

Still missing core piece: model needs *numbers*, not token lists. Next sections convert clean tokens into numerical vectors, starting with simplest method and building upward.

## Bag of Words: Counting Our Way to Numbers

Return to five emails, now cleaned and tokenized. Need numbers. Simplest method: count words.

*Mise en place* ends here. Cooking starts. Build **vocabulary**: catalog of unique words, each with numbered slot.

Across five emails, suppose unique tokens are {buy, cheap, pills, now, meeting, tomorrow, won, free, tickets, claim, review, quarterly, report, discount}. Total: 14 words. Each email becomes length-14 vector, one slot per vocabulary word.

**Bag of Words** fills each slot with count of how many times word appears in email. Email 5 ("discount pills buy buy buy") gets 3 in "buy", 1 in "pills", 1 in "discount", zeros elsewhere. Email 2 ("meeting at 3pm tomorrow") — after stop word and number removal — might get 1 in "meeting" and 1 in "tomorrow", zeros elsewhere.

<figure class="dg">
<svg viewBox="0 0 480 288" role="img" aria-label="A grid with 5 email rows and 14 vocabulary columns. Each cell holds a word count. Email 5 has 3 in the buy column. Most cells are zero."><title>A grid with 5 email rows and 14 vocabulary columns. Each cell holds a word count. Email 5 has 3 in the buy column. Most cells are zero.</title><desc>Each email becomes one row of word counts. Most cells are zero, and word order is gone.</desc>
<text class="h" x="20" y="22">Bag of Words: 5 emails × 14 words</text>
<text class="s" x="77.0" y="94" transform="rotate(-60 77.0 94)">buy</text>
<text class="s" x="103.0" y="94" transform="rotate(-60 103.0 94)">cheap</text>
<text class="s" x="129.0" y="94" transform="rotate(-60 129.0 94)">pills</text>
<text class="s" x="155.0" y="94" transform="rotate(-60 155.0 94)">now</text>
<text class="s" x="181.0" y="94" transform="rotate(-60 181.0 94)">meeting</text>
<text class="s" x="207.0" y="94" transform="rotate(-60 207.0 94)">tomorrow</text>
<text class="s" x="233.0" y="94" transform="rotate(-60 233.0 94)">won</text>
<text class="s" x="259.0" y="94" transform="rotate(-60 259.0 94)">free</text>
<text class="s" x="285.0" y="94" transform="rotate(-60 285.0 94)">tickets</text>
<text class="s" x="311.0" y="94" transform="rotate(-60 311.0 94)">claim</text>
<text class="s" x="337.0" y="94" transform="rotate(-60 337.0 94)">review</text>
<text class="s" x="363.0" y="94" transform="rotate(-60 363.0 94)">quarterly</text>
<text class="s" x="389.0" y="94" transform="rotate(-60 389.0 94)">report</text>
<text class="s" x="415.0" y="94" transform="rotate(-60 415.0 94)">discount</text>
<text class="s" x="50" y="118" text-anchor="end">E1</text>
<rect class="bxa" x="60" y="100" width="26" height="26"/>
<text class="s" x="73.0" y="118" text-anchor="middle">1</text>
<rect class="bxa" x="86" y="100" width="26" height="26"/>
<text class="s" x="99.0" y="118" text-anchor="middle">1</text>
<rect class="bxa" x="112" y="100" width="26" height="26"/>
<text class="s" x="125.0" y="118" text-anchor="middle">1</text>
<rect class="bxa" x="138" y="100" width="26" height="26"/>
<text class="s" x="151.0" y="118" text-anchor="middle">1</text>
<rect class="bx" x="164" y="100" width="26" height="26"/>
<text class="s m" x="177.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="190" y="100" width="26" height="26"/>
<text class="s m" x="203.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="216" y="100" width="26" height="26"/>
<text class="s m" x="229.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="242" y="100" width="26" height="26"/>
<text class="s m" x="255.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="268" y="100" width="26" height="26"/>
<text class="s m" x="281.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="294" y="100" width="26" height="26"/>
<text class="s m" x="307.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="320" y="100" width="26" height="26"/>
<text class="s m" x="333.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="346" y="100" width="26" height="26"/>
<text class="s m" x="359.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="372" y="100" width="26" height="26"/>
<text class="s m" x="385.0" y="117" text-anchor="middle">·</text>
<rect class="bx" x="398" y="100" width="26" height="26"/>
<text class="s m" x="411.0" y="117" text-anchor="middle">·</text>
<text class="s" x="50" y="144" text-anchor="end">E2</text>
<rect class="bx" x="60" y="126" width="26" height="26"/>
<text class="s m" x="73.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="86" y="126" width="26" height="26"/>
<text class="s m" x="99.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="112" y="126" width="26" height="26"/>
<text class="s m" x="125.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="138" y="126" width="26" height="26"/>
<text class="s m" x="151.0" y="143" text-anchor="middle">·</text>
<rect class="bxa" x="164" y="126" width="26" height="26"/>
<text class="s" x="177.0" y="144" text-anchor="middle">1</text>
<rect class="bxa" x="190" y="126" width="26" height="26"/>
<text class="s" x="203.0" y="144" text-anchor="middle">1</text>
<rect class="bx" x="216" y="126" width="26" height="26"/>
<text class="s m" x="229.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="242" y="126" width="26" height="26"/>
<text class="s m" x="255.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="268" y="126" width="26" height="26"/>
<text class="s m" x="281.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="294" y="126" width="26" height="26"/>
<text class="s m" x="307.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="320" y="126" width="26" height="26"/>
<text class="s m" x="333.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="346" y="126" width="26" height="26"/>
<text class="s m" x="359.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="372" y="126" width="26" height="26"/>
<text class="s m" x="385.0" y="143" text-anchor="middle">·</text>
<rect class="bx" x="398" y="126" width="26" height="26"/>
<text class="s m" x="411.0" y="143" text-anchor="middle">·</text>
<text class="s" x="50" y="170" text-anchor="end">E3</text>
<rect class="bx" x="60" y="152" width="26" height="26"/>
<text class="s m" x="73.0" y="169" text-anchor="middle">·</text>
<rect class="bx" x="86" y="152" width="26" height="26"/>
<text class="s m" x="99.0" y="169" text-anchor="middle">·</text>
<rect class="bx" x="112" y="152" width="26" height="26"/>
<text class="s m" x="125.0" y="169" text-anchor="middle">·</text>
<rect class="bxa" x="138" y="152" width="26" height="26"/>
<text class="s" x="151.0" y="170" text-anchor="middle">1</text>
<rect class="bx" x="164" y="152" width="26" height="26"/>
<text class="s m" x="177.0" y="169" text-anchor="middle">·</text>
<rect class="bx" x="190" y="152" width="26" height="26"/>
<text class="s m" x="203.0" y="169" text-anchor="middle">·</text>
<rect class="bxa" x="216" y="152" width="26" height="26"/>
<text class="s" x="229.0" y="170" text-anchor="middle">1</text>
<rect class="bxa" x="242" y="152" width="26" height="26"/>
<text class="s" x="255.0" y="170" text-anchor="middle">1</text>
<rect class="bxa" x="268" y="152" width="26" height="26"/>
<text class="s" x="281.0" y="170" text-anchor="middle">1</text>
<rect class="bxa" x="294" y="152" width="26" height="26"/>
<text class="s" x="307.0" y="170" text-anchor="middle">1</text>
<rect class="bx" x="320" y="152" width="26" height="26"/>
<text class="s m" x="333.0" y="169" text-anchor="middle">·</text>
<rect class="bx" x="346" y="152" width="26" height="26"/>
<text class="s m" x="359.0" y="169" text-anchor="middle">·</text>
<rect class="bx" x="372" y="152" width="26" height="26"/>
<text class="s m" x="385.0" y="169" text-anchor="middle">·</text>
<rect class="bx" x="398" y="152" width="26" height="26"/>
<text class="s m" x="411.0" y="169" text-anchor="middle">·</text>
<text class="s" x="50" y="196" text-anchor="end">E4</text>
<rect class="bx" x="60" y="178" width="26" height="26"/>
<text class="s m" x="73.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="86" y="178" width="26" height="26"/>
<text class="s m" x="99.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="112" y="178" width="26" height="26"/>
<text class="s m" x="125.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="138" y="178" width="26" height="26"/>
<text class="s m" x="151.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="164" y="178" width="26" height="26"/>
<text class="s m" x="177.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="190" y="178" width="26" height="26"/>
<text class="s m" x="203.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="216" y="178" width="26" height="26"/>
<text class="s m" x="229.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="242" y="178" width="26" height="26"/>
<text class="s m" x="255.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="268" y="178" width="26" height="26"/>
<text class="s m" x="281.0" y="195" text-anchor="middle">·</text>
<rect class="bx" x="294" y="178" width="26" height="26"/>
<text class="s m" x="307.0" y="195" text-anchor="middle">·</text>
<rect class="bxa" x="320" y="178" width="26" height="26"/>
<text class="s" x="333.0" y="196" text-anchor="middle">1</text>
<rect class="bxa" x="346" y="178" width="26" height="26"/>
<text class="s" x="359.0" y="196" text-anchor="middle">1</text>
<rect class="bxa" x="372" y="178" width="26" height="26"/>
<text class="s" x="385.0" y="196" text-anchor="middle">1</text>
<rect class="bx" x="398" y="178" width="26" height="26"/>
<text class="s m" x="411.0" y="195" text-anchor="middle">·</text>
<text class="s" x="50" y="222" text-anchor="end">E5</text>
<rect class="bxw" x="60" y="204" width="26" height="26"/>
<text class="s" x="73.0" y="222" text-anchor="middle">3</text>
<rect class="bx" x="86" y="204" width="26" height="26"/>
<text class="s m" x="99.0" y="221" text-anchor="middle">·</text>
<rect class="bxa" x="112" y="204" width="26" height="26"/>
<text class="s" x="125.0" y="222" text-anchor="middle">1</text>
<rect class="bx" x="138" y="204" width="26" height="26"/>
<text class="s m" x="151.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="164" y="204" width="26" height="26"/>
<text class="s m" x="177.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="190" y="204" width="26" height="26"/>
<text class="s m" x="203.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="216" y="204" width="26" height="26"/>
<text class="s m" x="229.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="242" y="204" width="26" height="26"/>
<text class="s m" x="255.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="268" y="204" width="26" height="26"/>
<text class="s m" x="281.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="294" y="204" width="26" height="26"/>
<text class="s m" x="307.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="320" y="204" width="26" height="26"/>
<text class="s m" x="333.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="346" y="204" width="26" height="26"/>
<text class="s m" x="359.0" y="221" text-anchor="middle">·</text>
<rect class="bx" x="372" y="204" width="26" height="26"/>
<text class="s m" x="385.0" y="221" text-anchor="middle">·</text>
<rect class="bxa" x="398" y="204" width="26" height="26"/>
<text class="s" x="411.0" y="222" text-anchor="middle">1</text>
<text class="s m" x="20" y="256">17 of 70 cells are not zero. With 50,000 words,</text>
<text class="s m" x="20" y="274">about 99.6% are zero, so keep the matrix sparse.</text>
</svg>
<figcaption>Each email becomes one row of word counts. Most cells are zero, and word order is gone.</figcaption>
</figure>

Whole algorithm: count words. Ignore word order, grammar, sentence structure, tone, meaning. Name fits. Treat document like bag, shake it, keep only which words fell out and how many.

"The dog bit the man" and "the man bit the dog" give identical BoW vectors. Serious flaw. Real flaw. Fix comes later.

```python
from sklearn.feature_extraction.text import CountVectorizer

emails = [
    "buy cheap pills now",
    "meeting tomorrow",
    "won free tickets claim now",
    "review the quarterly report",
    "discount pills buy buy buy",
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

print("Vocabulary:", list(vectorizer.get_feature_names_out()))
print()
for i, email in enumerate(emails):
    print(f"  Email {i+1}: {X.toarray()[i]}")
```

`CountVectorizer` builds vocabulary and counts in one step. It returns **sparse matrix**, storing nonzero values efficiently. For tiny example, we call `.toarray()` to see full matrix. In production with vocabularies of 50,000+ words, keep it sparse. Typical document uses maybe 200 of 50,000 words, so 99.6% of entries are zero. Dense storage wastes memory.

**Binary BoW** replaces counts with 0 or 1 — presence, not frequency. For short texts like tweets, presence often matters more than whether word appears once or three times.

Text is now numbers. Good. Problem remains: BoW weights every word equally. In spam filter, "now" appears in spam and legitimate mail, so weak signal. "pills" appears only in spam, so strong signal. BoW cannot tell difference. Both count as one.

## TF-IDF: Making Counts Intelligent

We want smarter representation: words in almost every email should matter less; words in only one or two emails should matter more.

**TF-IDF** — Term Frequency times Inverse Document Frequency — formalizes that idea. Start with BoW count, then multiply by factor that rewards rare words and penalizes common ones.

### Term Frequency

First half: **Term Frequency**, TF(t, d), measures how often term *t* appears in document *d*. Simplest form is raw count — what BoW already gives us. "Buy" appears 3 times in Email 5, so TF("buy", Email 5) = 3. Some variants divide by document length, but raw count is common start.

### Inverse Document Frequency

Second half: **Inverse Document Frequency**, IDF(t), measures how rare term is across whole collection of documents, or **corpus**. Formula:

`IDF(t) = log(N / df(t))`

N = total document count. df(t) = number of documents containing term *t*.

Trace it on five emails. N = 5.

Consider "pills". It appears in Email 1 and Email 5, so df("pills") = 2. IDF("pills") = log(5/2) ≈ 0.916. Solid positive weight. Word is somewhat rare.

Now consider "now". It appears in Emails 1 and 3, so df("now") = 2. IDF("now") = log(5/2) ≈ 0.916. Same rarity, same weight. IDF alone cannot separate them.

If word appears in all five emails, df = 5 and IDF = log(5/5) = 0. Weight goes to zero. Word tells us nothing about which email is which. Core point: IDF automatically suppresses common words that do not help.

If word appears in only one email — say "quarterly" in Email 4 — then df("quarterly") = 1 and IDF = log(5/1) ≈ 1.609. Highest weight. Makes sense: "quarterly" uniquely identifies Email 4.

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="Bar chart of IDF against document frequency for N = 5: df 1 gives 1.609, df 2 gives 0.916, df 3 gives 0.511, df 4 gives 0.223, df 5 gives 0."><title>Bar chart of IDF against document frequency for N = 5: df 1 gives 1.609, df 2 gives 0.916, df 3 gives 0.511, df 4 gives 0.223, df 5 gives 0.</title><desc>The rarer the word, the higher its IDF. A word in every email gets weight zero.</desc>
<text class="h" x="20" y="22">IDF(t) = log(5 / df), N = 5 emails</text>
<path class="ln" d="M70,230 H470 M70,230 V44"/>
<text class="s m" x="64" y="234" text-anchor="end">0</text>
<text class="s m" x="64" y="184.0" text-anchor="end">0.5</text>
<line class="gr" x1="70" y1="180.0" x2="470" y2="180.0"/>
<text class="s m" x="64" y="134.0" text-anchor="end">1.0</text>
<line class="gr" x1="70" y1="130.0" x2="470" y2="130.0"/>
<text class="s m" x="64" y="84.0" text-anchor="end">1.5</text>
<line class="gr" x1="70" y1="80.0" x2="470" y2="80.0"/>
<rect class="bxo" x="88" y="69.1" width="44" height="160.9"/>
<text class="s" x="110" y="63.1" text-anchor="middle">1.609</text>
<text class="s" x="110" y="248" text-anchor="middle">1</text>
<text class="s ok" x="110" y="266" text-anchor="middle">quarterly</text>
<rect class="bxa" x="166" y="138.4" width="44" height="91.6"/>
<text class="s" x="188" y="132.4" text-anchor="middle">0.916</text>
<text class="s" x="188" y="248" text-anchor="middle">2</text>
<text class="s ac" x="188" y="282" text-anchor="middle">pills, buy</text>
<rect class="bxa" x="244" y="178.9" width="44" height="51.1"/>
<text class="s" x="266" y="172.9" text-anchor="middle">0.511</text>
<text class="s" x="266" y="248" text-anchor="middle">3</text>
<rect class="bxa" x="322" y="207.7" width="44" height="22.3"/>
<text class="s" x="344" y="201.7" text-anchor="middle">0.223</text>
<text class="s" x="344" y="248" text-anchor="middle">4</text>
<line class="lw" x1="400" y1="230" x2="444" y2="230"/>
<text class="s" x="422" y="224.0" text-anchor="middle">0.000</text>
<text class="s" x="422" y="248" text-anchor="middle">5</text>
<text class="s wa" x="422" y="266" text-anchor="middle">in all 5</text>
<text class="s m" x="275" y="306" text-anchor="middle">df = emails that contain the word</text>
</svg>
<figcaption>The rarer the word, the higher its IDF. A word in every email gets weight zero.</figcaption>
</figure>

### Why the Logarithm?

Why log? Without it, word in 1 of 1,000 documents gets weight 1,000; word in 1 of 10,000 gets 10,000. That makes rarity scale linearly, but informativeness does not. Jump from 50% coverage to 10% matters far more than jump from 0.1% to 0.02%.

Logarithm captures **diminishing return**. Same function appears in information theory — Shannon's self-information is −log(P), negative log of event probability. IDF measures similar thing: surprise, or **information content**, of seeing word. Common words bring little surprise. Rare words bring more.

### The Combined Score

Final TF-IDF score combines both parts:

`TF-IDF(t, d) = TF(t, d) × IDF(t)`

Word scores high when it is frequent in *this specific document* (high TF) but rare across *whole corpus* (high IDF). That kind of word tells us what document is about. "Buy" appears 3 times in Email 5 and only in 2 of 5 emails, so TF-IDF = 3 × 0.916 ≈ 2.75. Strong signal. Word appearing everywhere gets TF-IDF = 0 no matter how often it appears.

See it on our emails:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

emails = [
    "buy cheap pills now",
    "meeting tomorrow",
    "won free tickets claim now",
    "review the quarterly report",
    "discount pills buy buy buy",
]

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(emails)

# Which words have the highest TF-IDF in each email?
feature_names = tfidf.get_feature_names_out()
for i, email in enumerate(emails):
    row = X.toarray()[i]
    top_idx = row.argsort()[-3:][::-1]  # top 3 words
    top_words = [(feature_names[j], round(row[j], 3)) for j in top_idx if row[j] > 0]
    print(f"  Email {i+1}: {top_words}")
# Email 1: [('cheap', 0.582), ('pills', 0.47), ('buy', 0.47)]
# Email 2: [('tomorrow', 0.707), ('meeting', 0.707)]
# Email 3: [('tickets', 0.464), ('won', 0.464), ('claim', 0.464)]
# Email 4: [('quarterly', 0.5), ('review', 0.5), ('report', 0.5)]
# Email 5: [('buy', 0.883), ('discount', 0.365), ('pills', 0.294)]
```

Top words show result. TF-IDF surfaces characterizing terms automatically: "cheap", "pills", "buy" for spam; "meeting", "tomorrow" for calendar; "quarterly", "review", "report" for work email. No spam rules given. TF-IDF still highlights useful words.

### Measuring Similarity with Cosine

With TF-IDF vectors, we can measure document similarity. Standard metric: **cosine similarity**, cosine of angle between vectors. Value 1.0 means same direction, so same topic. Value 0.0 means perpendicular, so unrelated.

Why cosine, not Euclidean distance? Cosine ignores length. A 5,000-word article and 50-word abstract on same topic have different magnitudes but similar direction. Cosine captures direction. Euclidean says far apart because one vector is longer. In spam filter, short "buy pills" and long "buy cheap pills now buy them today" should look similar. Cosine does that.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Two vectors point the same way, one short and one long. The angle between them is zero, so cosine is 1, but the Euclidean distance between their tips is large. A third vector points another way, with a wide angle."><title>Two vectors point the same way, one short and one long. The angle between them is zero, so cosine is 1, but the Euclidean distance between their tips is large. A third vector points another way, with a wide angle.</title><desc>Cosine looks only at direction, so a short and a long email on the same topic still match.</desc>
<defs><marker id="b1101g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1101g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b1101g3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same topic, different length</text>
<path class="ln" d="M60,250 H460 M60,250 V40"/>
<text class="s m" x="460" y="268" text-anchor="end">count of "buy"</text>
<text class="s m" x="54" y="36">count of "pills"</text>
<path class="lo" d="M60,250 L380,90" marker-end="url(#b1101g2)"/>
<text class="s ok" x="392" y="96">long email</text>
<path class="la" d="M60,250 L160,200" marker-end="url(#b1101g)"/>
<text class="s ac" x="168" y="218">short email</text>
<path class="lw dash" d="M153,186 L373,76"/>
<path class="lw" d="M149,178 l8,16 M369,68 l8,16"/>
<text class="s wa" x="150" y="128">Euclid: far</text>
<path class="ln" d="M60,250 L140,90" marker-end="url(#b1101g3)"/>
<text class="s m" x="146" y="92">other topic: low cos</text>
<path class="ln" d="M104.7,227.6 A50,50 0 0 0 82.4,205.3"/>
<text class="s ac" x="200" y="240">same direction: cos ≈ 1</text>
</svg>
<figcaption>Cosine looks only at direction, so a short and a long email on the same topic still match.</figcaption>
</figure>

```python
sim = cosine_similarity(X)
print("Email 1 vs Email 5:", round(sim[0][4], 3))
# ~0.55 — both mention "buy" and "pills"

print("Email 1 vs Email 4:", round(sim[0][3], 3))
# ~0.0 — no shared vocabulary at all

print("Email 2 vs Email 4:", round(sim[1][3], 3))
# ~0.0 — different topics entirely
```

Email 1 and Email 5 share buying-pills vocabulary, so similarity is positive. Spam emails cluster. Legitimate emails sit farther away. Classifier can draw boundary between clusters. TF-IDF + logistic regression often works like that.

#### Why sklearn's Numbers Look Different From Hand Calculations

Hand calculation and sklearn output differ because `TfidfVectorizer` uses smoothed IDF: `log((1 + N) / (1 + df(t))) + 1`. This avoids division by zero and never fully zeros a term. It also L2-normalizes each document vector to unit length, so dot product equals cosine similarity. Same concept. sklearn adds engineering guardrails.

## N-grams: A Partial Fix for Word Order

Bag-of-words assumption keeps hurting: word order does not matter. "The dog bit the man" and "the man bit the dog" match. In spam filter, "not spam" and "spam not" also match.

**N-grams** partially fix this. Keep individual words (**unigrams**) and also consecutive pairs (**bigrams**) or triples (**trigrams**). Vocabulary now includes items like "buy cheap", "cheap pills", "not spam." Then "not spam" differs from "spam" alone.

```python
from sklearn.feature_extraction.text import CountVectorizer

emails = [
    "buy cheap pills now",
    "meeting tomorrow",
    "won free tickets claim now",
]

unigram = CountVectorizer(ngram_range=(1, 1))
bigram  = CountVectorizer(ngram_range=(1, 2))
trigram = CountVectorizer(ngram_range=(1, 3))

X1 = unigram.fit_transform(emails)
X2 = bigram.fit_transform(emails)
X3 = trigram.fit_transform(emails)

print(f"  Unigrams only:  {X1.shape[1]} features")
print(f"  Uni + Bigrams:  {X2.shape[1]} features")
print(f"  Uni + Bi + Tri: {X3.shape[1]} features")
```

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="The sentence buy cheap pills now has 4 unigrams, 3 bigrams and 2 trigrams. For the 3 example emails the feature count grows from 10 with unigrams to 18 with bigrams to 23 with trigrams."><title>The sentence buy cheap pills now has 4 unigrams, 3 bigrams and 2 trigrams. For the 3 example emails the feature count grows from 10 with unigrams to 18 with bigrams to 23 with trigrams.</title><desc>Each larger n adds overlapping windows, so the vocabulary grows fast: 10, then 18, then 23 features here.</desc>
<text class="h" x="20" y="22">Windows over "buy cheap pills now"</text>
<rect class="bx" x="20" y="36" width="90" height="28" rx="4"/><text class="s" x="65" y="54" text-anchor="middle">buy</text>
<rect class="bx" x="120" y="36" width="90" height="28" rx="4"/><text class="s" x="165" y="54" text-anchor="middle">cheap</text>
<rect class="bx" x="220" y="36" width="90" height="28" rx="4"/><text class="s" x="265" y="54" text-anchor="middle">pills</text>
<rect class="bx" x="320" y="36" width="90" height="28" rx="4"/><text class="s" x="365" y="54" text-anchor="middle">now</text>
<text class="s m" x="430" y="54">n=1: 4</text>
<text class="s m" x="430" y="90">n=2: 3</text>
<path class="la" d="M26,76 V82 H204 V76"/>
<path class="la" d="M126,88 V94 H304 V88"/>
<path class="la" d="M226,76 V82 H404 V76"/>
<text class="s m" x="430" y="126">n=3: 2</text>
<path class="lw" d="M26,112 V118 H304 V112"/>
<path class="lw" d="M126,124 V130 H404 V124"/>
<line class="gr" x1="20" y1="148" x2="460" y2="148"/>
<text class="h" x="20" y="172">Features for the 3 example emails</text>
<text class="s mono" x="20" y="206">(1, 1)</text>
<rect class="bx" x="80" y="188" width="140" height="24"/>
<text class="s" x="228" y="205">10</text>
<text class="s mono" x="20" y="240">(1, 2)</text>
<rect class="bxa" x="80" y="222" width="252" height="24"/>
<text class="s" x="340" y="239">18</text>
<text class="s mono" x="20" y="274">(1, 3)</text>
<rect class="bxw" x="80" y="256" width="322" height="24"/>
<text class="s" x="410" y="273">23</text>
<text class="s m" x="20" y="306">Bigger n: more columns, more zeros</text>
</svg>
<figcaption>Each larger n adds overlapping windows, so the vocabulary grows fast: 10, then 18, then 23 features here.</figcaption>
</figure>

Tradeoff: vocabulary explosion. If you have 50,000 unigrams, adding bigrams might push you to 500,000 features. Trigrams can push into millions. Vectors get longer and sparser. Eventually storage cost for mostly-zero vectors outweighs extra signal.

There are also **character n-grams**: character sequences instead of word sequences. Character trigrams for "spam" include "spa" and "pam". Useful for language detection and misspellings. "v1agra" misses "viagra" at word level but shares many character trigrams. Spammers dodge word-level filters. Character n-grams make that harder.

N-grams are bandage, not cure. They capture local order within 2-3 word window, not long-range dependencies. "I would not recommend this product" has 2 words between "not" and "product". No bigram or trigram captures that relation. For longer dependencies, use sequence-aware models like embeddings and transformers.

## Domain-Specific Cleaning: Where Rules Change

Each domain changes rules. Pipeline that works for news can fail on tweets, break on medical records, and produce nonsense on legal briefs. *Mise en place* changes with cuisine.

### Social Media

Tweets and posts are different beasts. They contain @mentions, #hashtags, URLs, emojis, slang ("u" for "you", "gr8" for "great"), and creative spelling ("sooooo goood"). Standard tokenizer mangles this. NLTK's `TweetTokenizer` is built for it: preserves hashtags, handles repeated characters, keeps emoticons intact.

```python
from nltk.tokenize import TweetTokenizer

tweet = "@realUser This is sooooo good!!! 😊 #NLP #winning"
tokenizer = TweetTokenizer(strip_handles=True, reduce_len=True)
print(tokenizer.tokenize(tweet))
# ['This', 'is', 'sooo', 'good', '!', '!', '!', '😊', '#NLP', '#winning']
```

Notice `reduce_len=True` turns "sooooo" into "sooo" (max three repeated characters). Emoji stays as token — for sentiment analysis, 😊 can carry more signal than most words. Hashtags stay intact because they often encode topic: #NLP says what tweet is about.

Decisions stack fast. Keep hashtags as-is or segment them ("MachineLearning" → "machine learning")? Translate emojis to text ("😊" → "smiling face") or keep symbols? Expand slang or leave it? Choice depends on downstream task. Single universal answer rarely exists.

### Medical Text

Clinical notes are minefield of abbreviations, shorthand, and jargon. "Pt" means "patient." "q.d." means "once daily" (from Latin *quaque die*). "PRN" means "as needed." Standard NLP tools miss this. Tokenizer that splits on periods destroys "q.d." and "b.i.d." Lowercasing loses distinction between "AIDS" and "aids." Medical NLP often needs specialized tokenizers and abbreviation dictionaries, such as scispaCy, spaCy model trained on biomedical text.

### Legal Text

Legal documents use section references ("§ 230"), case citations ("Brown v. Board of Education, 347 U.S. 483 (1954)"), Latin phrases ("habeas corpus", "amicus curiae"), and paragraph-long sentences. Sentence tokenizer trained on news will choke on 200-word sentence with embedded citations. Legal NLP often needs custom sentence splitters that understand citation patterns and parenthetical references.

Meta-lesson: read real data before building pipeline. Inspect edge cases, abbreviations, formatting quirks, domain patterns. Pipeline must fit actual data, not clean tutorial examples.

## Putting It All Together

Build complete spam-filter pipeline: raw text to trained classifier. All pieces meet here.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import numpy as np

# Our tiny labeled dataset (in production, you'd have thousands)
emails = [
    "buy cheap pills now",
    "meeting at 3pm tomorrow",
    "you won FREE tickets claim NOW",
    "can you review the quarterly report",
    "DISCOUNT pills buy buy buy",
    "lunch plans for friday",
    "earn money fast click here",
    "project deadline extended to next week",
    "free trial limited offer act now",
    "team standup moved to 10am",
]
labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = spam, 0 = not spam

# The pipeline: TF-IDF → Logistic Regression
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,          # normalize case
        stop_words="english",    # remove English stop words
        ngram_range=(1, 2),      # unigrams + bigrams
        max_features=1000,       # cap vocabulary size
    )),
    ("clf", LogisticRegression()),
])

pipe.fit(emails, labels)

# Test on new emails
test_emails = [
    "buy discount products today",
    "can we reschedule the meeting",
    "free money click now",
]
predictions = pipe.predict(test_emails)
for email, pred in zip(test_emails, predictions):
    print(f"  {'SPAM' if pred == 1 else 'HAM ':>4}  ←  {email}")
```

`Pipeline` chains TF-IDF transformation and classifier into one object. When we call `pipe.fit()`, it fits vectorizer on training text, then trains classifier on resulting vectors. When we call `pipe.predict()`, new text flows through same normalization, tokenization, and vectorization before classification. No leakage. No inconsistency.

In production, add more steps: custom preprocessing, hyperparameter tuning with `GridSearchCV`, evaluation on proper test set. Skeleton stays same: raw text → transformations → numbers → model. That is text pipeline.

New datasets still break assumptions — HTML tags left unstripped, Unicode cases normalizer missed, more. Pipeline is never truly "done." It evolves as data teaches you.

## Recall

1. Why does lowercasing help the spam filter but can hurt named entity recognition?
2. Why did the sentiment classifier label "this movie is not good" as positive?
3. What is the difference between stemming and lemmatization?
4. What IDF weight does a word get if it appears in every document, and why?
5. Why use cosine similarity instead of Euclidean distance for TF-IDF vectors?

<details><summary>Answers</summary>

1. It collapses "Buy", "BUY" and "buy" into one token. But it destroys casing signal ("US" becomes "us", "Apple" becomes "apple"), and in NER casing may be the only clue that separates a proper noun from a common noun.
2. "not" was on the stop word list. Removing it turned "not good" into "good", so the meaning flipped.
3. Stemming chops suffixes with rules, with no dictionary: fast but gives fragments like "fli" and "univers". Lemmatization uses a dictionary or morphological analysis (often with a POS hint) to return the real base form, like "mice" to "mouse" and "better" to "good".
4. IDF = log(N / df). If df = N, IDF = log(1) = 0, so the word's TF-IDF is 0: it tells nothing about which document is which.
5. Cosine compares direction and ignores length, so a long and a short document on the same topic still look similar. Euclidean distance says they are far apart because one vector is longer.

</details>

## Related on BackpropBytes

- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
- [006 — ASCII and Unicode](../topics/006-ascii-and-unicode.html)
- [Text: UTF-8 and str vs bytes](../learn/04-text-utf-8-and-str-vs-bytes.html)
- [060 — Sparse Matrices — When Your Data is Mostly Nothing](../topics/060-sparse-matrices-when-your-data-is-mostly-nothing.html)
- [08 NLP & Applications](../parts/08-nlp-applications.html)
