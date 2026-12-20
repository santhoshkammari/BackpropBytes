# 353 — Multilingual

**Part:** 09 Large Language Models
**Section:** Building With LLMs — Prompting, Structured Output, Context & RAG
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → read primary sources → measure → write the shape first → fill with verified facts

## What we are looking at

A multilingual LLM is one model that reads and writes many languages. That sounds like a translation feature, but it is really a representation problem: the tokenizer must turn every script into tokens, the model must map different languages onto a shared space, and the training data must cover each language well enough to keep quality and safety from collapsing outside English.

The syllabus splits the topic into eight notes:

1. Multilingual challenges
2. Tokenizer fertility and overhead
3. Script mixing and code-switching
4. Low-resource language challenges
5. Shared multilingual spaces
6. Cross-lingual transfer
7. Multilingual LLMs
8. Multilingual instruction tuning

This report walks each one, with the numbers that matter and the sources where they come from.

---

## 0. The one-paragraph version

Text is not free. The same sentence costs a different number of tokens in each language, and that number sets what you pay, how fast the model answers, and how much content fits in the context window. English sits at the cheap end of almost every tokenizer because English dominated the training corpus of the tokenizer. The model then shares one set of parameters across all languages, which lets English supervision transfer to other languages (cross-lingual transfer) but also makes languages compete for capacity (interference). Instruction tuning and safety tuning are even more English-heavy than pretraining, so the multilingual gap gets worse after alignment, not better.

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="Tokens needed for the same 50 FLORES sentences, relative to English. GPT-4's cl100k tokenizer: English 1.0, Hindi 4.8, Arabic 3.0, Thai 4.5, Tamil 7.8, Telugu 8.3, Burmese 11.7. GPT-4o's o200k tokenizer: 1.0, 1.6, 1.4, 2.0, 2.1, 1.9, 3.2.">
<text class="h" x="20" y="22">Same content, token count vs English</text>
<rect class="fa" x="20" y="34" width="10" height="10" rx="2"/><text class="s m" x="36" y="44">GPT-4 (cl100k)</text>
<rect class="fo" x="150" y="34" width="10" height="10" rx="2"/><text class="s m" x="166" y="44">GPT-4o (o200k)</text>
<text class="s mono" x="100" y="74" text-anchor="end">English</text>
<rect class="fa" x="110" y="62" width="26.7" height="9" rx="2"/>
<rect class="fo" x="110" y="73" width="26.7" height="9" rx="2"/>
<text class="s m" x="141" y="72">1.0×</text>
<text class="s mono" x="100" y="110" text-anchor="end">Hindi</text>
<rect class="fa" x="110" y="98" width="128" height="9" rx="2"/>
<rect class="fo" x="110" y="109" width="42.7" height="9" rx="2"/>
<text class="s m" x="243" y="108">4.8×</text><text class="s m" x="158" y="119">1.6×</text>
<text class="s mono" x="100" y="146" text-anchor="end">Arabic</text>
<rect class="fa" x="110" y="134" width="80" height="9" rx="2"/>
<rect class="fo" x="110" y="145" width="37.3" height="9" rx="2"/>
<text class="s m" x="195" y="144">3.0×</text><text class="s m" x="152" y="155">1.4×</text>
<text class="s mono" x="100" y="182" text-anchor="end">Thai</text>
<rect class="fa" x="110" y="170" width="120" height="9" rx="2"/>
<rect class="fo" x="110" y="181" width="53.3" height="9" rx="2"/>
<text class="s m" x="235" y="180">4.5×</text><text class="s m" x="168" y="191">2.0×</text>
<text class="s mono" x="100" y="218" text-anchor="end">Tamil</text>
<rect class="fa" x="110" y="206" width="208" height="9" rx="2"/>
<rect class="fo" x="110" y="217" width="56" height="9" rx="2"/>
<text class="s m" x="323" y="216">7.8×</text><text class="s m" x="171" y="227">2.1×</text>
<text class="s mono" x="100" y="254" text-anchor="end">Telugu</text>
<rect class="fa" x="110" y="242" width="221.3" height="9" rx="2"/>
<rect class="fo" x="110" y="253" width="50.7" height="9" rx="2"/>
<text class="s m" x="336" y="252">8.3×</text><text class="s m" x="166" y="263">1.9×</text>
<text class="s mono" x="100" y="290" text-anchor="end">Burmese</text>
<rect class="fa" x="110" y="278" width="312" height="9" rx="2"/>
<rect class="fo" x="110" y="289" width="85.3" height="9" rx="2"/>
<text class="s m" x="427" y="288">11.7×</text><text class="s m" x="200" y="299">3.2×</text>
<text class="s m" x="20" y="322">Measured: FLORES-200 devtest, first 50 sentences, tiktoken.</text>
</svg>
<figcaption>Token cost is a language tax. The tax is not fixed: it depends on the tokenizer, and a better tokenizer can cut it by half or more.</figcaption>
</figure>

---

## 1. Multilingual challenges

A multilingual model fails in ways a monolingual one never does:

- **Unequal token cost.** The tokenizer compresses some languages better than others, so the same content uses different amounts of context and compute.
- **Unequal data.** Pretraining corpora are English-heavy; long-tail languages get a thin slice.
- **Unequal evaluation.** Most benchmarks are English or translated from English, so they measure translation quality as much as language ability.
- **Script and orthography.** Spaces, direction, combining marks, and romanization all break assumptions baked into text pipelines.
- **Interference.** Languages share parameters and compete for capacity; adding a language can hurt another.
- **Safety and alignment gaps.** Refusal behavior, toxicity filters, and instruction following are tuned mostly on English data.

The rest of this report takes them one at a time.

### 1.1 Tokenizer fertility and overhead

**Fertility** is the average number of tokens per word (sometimes per character, or per unit of meaning). English usually sits near 1.2–1.4 tokens per word for a good tokenizer; other languages can be several times higher.

Why it explodes:

- A subword tokenizer only has merges for sequences it saw often in its training corpus. If a script is rare in that corpus, words fall back to shorter pieces, eventually to single bytes.
- Byte-level BPE guarantees coverage (256 byte tokens) but not compression: a Devanagari character is 3 UTF-8 bytes, so a word with no merges can cost 3 tokens per character.
- Morphologically rich languages (Turkish, Finnish, Hungarian, many Indic languages) have long words built from many morphemes; without morpheme-level merges each word shatters.
- Abugida scripts (Devanagari, Thai, Tamil, Telugu, Burmese, Nepali) write vowels as combining marks. GPT-2's word regex `\p{L}+` treats only letters as word characters, so a pre-tokenizer can split a word at every vowel sign before BPE even starts.

I measured the gap myself on parallel text (FLORES-200 devtest, first 50 sentences per language, average tokens per sentence divided by the English average):

| Language | cl100k (GPT-4) | o200k (GPT-4o) | Qwen3 (151k) | tok/word, cl100k |
|---|---|---|---|---|
| English (eng_Latn) | 1.0× | 1.0× | 1.0× | 1.30 |
| Hindi (hin_Deva) | 4.8× | 1.6× | 4.3× | 5.04 |
| Arabic (arb_Arab) | 3.0× | 1.4× | 1.6× | 4.14 |
| Swahili (swh_Latn) | 1.9× | 1.5× | 1.9× | 2.52 |
| Zulu (zul_Latn) | 2.2× | 1.7× | 2.1× | 3.83 |
| Thai (tha_Thai) | 4.5× | 2.0× | 2.6× | 24.23 |
| Tamil (tam_Taml) | 7.8× | 2.1× | 6.0× | 12.22 |
| Telugu (tel_Telu) | 8.3× | 1.9× | 6.8× | 13.21 |
| Japanese (jpn_Jpan) | 2.4× | 1.7× | 1.4× | 60.50 |
| Korean (kor_Hang) | 2.3× | 1.5× | 1.6× | 4.32 |
| Burmese (mya_Mymr) | 11.7× | 3.2× | 8.7× | 29.46 |

(Tokens per word is misleading for Japanese because it has almost no spaces; the relative tokens-per-sentence column is the fair one.)

Reading the table:

- The gap is real and large: Burmese costs 11.7× English with cl100k.
- A retrained tokenizer can cut it a lot: o200k drops Telugu from 8.3× to 1.9×.
- Vocabulary size alone does not explain it: Qwen3's 151k vocabulary is worse than o200k on every Indic language here, because the merges were allocated differently.

Consequences (this is the "overhead"):

- **Money:** commercial APIs charge per token. The same document can cost 5–12× more in one language.
- **Latency and compute:** attention is quadratic in sequence length and every token needs a forward pass; 4× the tokens is roughly 4× the decoding steps.
- **Effective context:** a 128k-token window holds 4–12× less content in high-fertility languages.
- **Quality:** longer sequences mean more opportunities to lose information, and more tokens spent on the same meaning leave less room for reasoning.

Petrov et al. (2023), *Language Model Tokenizers Introduce Unfairness Between Languages*, measured up to **15×** differences between languages for the same text, even with tokenizers intentionally trained for multilingual support, and still over **4×** for character- and byte-level models on some pairs. Rust et al. (2021), *How Good is Your Tokenizer?*, showed the tokenizer matters as much as pretraining data size for monolingual downstream performance: languages adequately represented in a multilingual vocabulary show negligible degradation, and swapping in a monolingual tokenizer improves almost every task/language pair.

The overhead shows up in energy as well as money. *The Language Energy Tax* (arXiv:2612.18774) measured 14 languages and 6 tokenizers on FLORES+, and found that on short prompts, prompt and completion token counts explain **92.6–98.9%** of the within-model energy variation; a language indicator adds at most 0.061 percentage points to R². In other words, the language penalty is almost entirely a token-count penalty. Completion tokens cost about 4.1–4.5 J each versus 0.02–0.05 J per prompt token.

There is also an encoding-floor effect independent of vocabulary size: in UTF-8 byte-level BPE, a 3-byte character needs up to 3 fallback symbols when no merge applies. *Universal Byte-Level Encoding* (arXiv:2610.01984) routes 3–4-byte characters through UTF-16 instead, lowering the floor without raising it for any character, and reports 6–14% lower Gini dispersion of English-normalized token counts on FLORES-200 and 29–33% shorter inputs for byte-level models in the 39 FLORES-200 languages written mostly in 3-byte characters.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A word with no BPE merges falls back to UTF-8 bytes: म is 3 bytes, ै is 3 bytes, ं is 3 bytes, 9 bytes total. cl100k turns them into 4 tokens; o200k has a merged token for the whole syllable and uses 1.">
<text class="h" x="20" y="22">No merge? Then bytes become tokens</text>
<rect class="bx" x="20" y="40" width="70" height="30" rx="4"/><text x="55" y="60" text-anchor="middle">म</text>
<rect class="bx" x="100" y="40" width="70" height="30" rx="4"/><text x="135" y="60" text-anchor="middle">ै</text>
<rect class="bx" x="180" y="40" width="70" height="30" rx="4"/><text x="215" y="60" text-anchor="middle">ं</text>
<text class="s m" x="262" y="60">3 characters</text>
<path class="ln" d="M55,70 V92" marker-end="url(#r353a)"/><path class="ln" d="M135,70 V92" marker-end="url(#r353a)"/><path class="ln" d="M215,70 V92" marker-end="url(#r353a)"/>
<defs><marker id="r353a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="96" width="30" height="26" rx="3"/><text class="s mono" x="35" y="113" text-anchor="middle">E0</text>
<rect class="bxa" x="52" y="96" width="30" height="26" rx="3"/><text class="s mono" x="67" y="113" text-anchor="middle">A4</text>
<rect class="bxa" x="84" y="96" width="30" height="26" rx="3"/><text class="s mono" x="99" y="113" text-anchor="middle">AE</text>
<rect class="bxa" x="120" y="96" width="30" height="26" rx="3"/><text class="s mono" x="135" y="113" text-anchor="middle">E0</text>
<rect class="bxa" x="152" y="96" width="30" height="26" rx="3"/><text class="s mono" x="167" y="113" text-anchor="middle">A5</text>
<rect class="bxa" x="184" y="96" width="30" height="26" rx="3"/><text class="s mono" x="199" y="113" text-anchor="middle">88</text>
<rect class="bxa" x="220" y="96" width="30" height="26" rx="3"/><text class="s mono" x="235" y="113" text-anchor="middle">E0</text>
<rect class="bxa" x="252" y="96" width="30" height="26" rx="3"/><text class="s mono" x="267" y="113" text-anchor="middle">A4</text>
<rect class="bxa" x="284" y="96" width="30" height="26" rx="3"/><text class="s mono" x="299" y="113" text-anchor="middle">82</text>
<text class="s m" x="326" y="113">9 UTF-8 bytes</text>
<path class="gr" d="M20,142 H460"/>
<rect class="bxw" x="20" y="160" width="210" height="34" rx="5"/><text class="s" x="125" y="181" text-anchor="middle">cl100k: 4 tokens (म, �, �, ं)</text>
<rect class="bxo" x="250" y="160" width="210" height="34" rx="5"/><text class="s" x="355" y="181" text-anchor="middle">o200k: 1 merged token (मैं)</text>
<text class="s m" x="20" y="220">Both tokenizers cover the text; only one compresses it.</text>
<text class="s m" x="20" y="240">Coverage is a correctness promise; compression is a cost promise.</text>
<text class="s m" x="20" y="272">Lesson: byte fallback saves the model from &lt;unk&gt;,</text>
<text class="s m" x="20" y="290">but it charges 1 token per byte to the user.</text>
</svg>
<figcaption>Byte-level BPE always covers every script, but rare scripts pay for it: one Devanagari syllable is 9 bytes and cl100k spends 4 tokens on it, while o200k spends 1.</figcaption>
</figure>

### 1.2 Script mixing and code-switching

Two different things get mixed up here:

- **Code-switching / code-mixing:** two or more languages in one utterance ("yaar ye model ka output check karo"). Poplack's classic split is *inter-sentential* (switch between sentences), *intra-sentential* (switch inside a sentence), and *tag-switching* (a tag from one language inside another).
- **Script mixing:** one language written in more than one script. Hindi can be Devanagari, romanized Hindi, or Hinglish; Arabic dialects are often written in Arabizi (Arabic with Latin letters and digits); Nepali has a romanized form with no standard spelling.

Both break the tidy assumption behind most text pipelines: "a word is a run of letters in one script".

What goes wrong:

- **Pre-tokenization splits at script or mark boundaries.** GPT-2's word regex `\p{L}+` treats combining vowel signs as non-letters. In abugida scripts a vowel sign is written as a combining mark, so the regex splits a word at every vowel sign before BPE starts. Regmi et al. (2026), *Vowel Signs Are Not Letters*, measured this across 26 languages: all 17 abugidas were affected, from 1.47× (Tibetan) to 9.02× (Thai), while Latin, Cyrillic, Hangul and Han stay at exactly 1.00×. The same letters-only word class appears in 63.3% of the most-downloaded HF text-generation models.
- **Byte fallback.** With no merges for a script, the tokenizer emits UTF-8 bytes. One Devanagari syllable = 9 bytes = up to 9 tokens.
- **Romanization has no standard spelling.** "kya", "kia", "kyaa" are the same word; the tokenizer sees three different strings, and any downstream normalization is a modelling choice.
- **Language ID fails on short, mixed strings.** LID models are trained on monolingual text; a 3-word Hinglish message is confidently "English" or "Hindi" and the routing/prompting decision that depends on it is wrong.
- **Alignment and evaluation break.** Parallel corpora assume sentence-level translation, not intra-sentential switches; code-mixed test sets are small and often hand-labelled.

A concrete measurement (my run, tiktoken):

```
"मैं office जा रहा हूँ"   cl100k: 17 tokens   o200k: 5 tokens
"मैं"                    cl100k: 4 tokens    o200k: 1 token
"नमस्ते"                 cl100k: 6 tokens    o200k: 4 tokens
```

The word "office" costs 1 token in both. The Devanagari words cost 4–5 tokens in cl100k and 1 in o200k. That is the whole problem in one line: English is already cheap, and the mixed-script part is where the bill comes from.

Mixing also confuses the model, not just the tokenizer. *Output Language Confusion under Multilingual Prompt Contamination* (arXiv:2610.02926) prefixed English factual questions with an irrelevant Hindi sentence: Llama-3.1-8B answered in Devanagari in 58% of responses, and the raw exact-match hallucination proxy was 0.710. Manual review showed most script-switched answers were still semantically correct, so the adjusted rate was 0.470. A paragraph-length English distractor caused near-universal abstention (0.806–0.998). The lesson for RAG: mixed-language context can flip the output language and wreck string-match metrics even when the model understood the question.

Practical rules:

- Normalize Unicode (NFC) before counting or caching.
- Do not assume whitespace tokenization works for Chinese, Japanese, Thai, Lao, Khmer, or Burmese; use a tokenizer that was trained on them.
- For user-facing systems, let the user's language choose the output language explicitly; do not let LID guess from three words.
- Measure the token cost of your actual traffic per language, not just the English average.

### 1.3 Low-resource language challenges

"Low-resource" describes the data, not the people: a language can have millions of speakers and almost no web text, no parallel corpus, and no labelled benchmark.

The stack of shortages, from bottom to top:

1. **Monolingual text.** Pretraining needs billions of tokens; many languages have a few million. Web crawl is biased toward languages with more digital presence.
2. **Clean, deduplicated text.** Crawl for a low-resource language is often noisy, mixed-script, and full of boilerplate.
3. **Parallel data.** Translation and cross-lingual eval need sentence-aligned pairs; for most language pairs they barely exist.
4. **Labelled task data.** NER, QA, sentiment, safety labels: expensive and rare.
5. **Instruction data.** Human-written instructions and preferences in the language.
6. **Evaluation.** Benchmarks, native speakers to judge outputs, and the infrastructure to run them.
7. **Deployment.** Serving, monitoring, and fallback for a language with little traffic.

Known results:

- **NLLB (No Language Left Behind)** scaled MT to 202 languages with a sparse mixture-of-experts model and reported large BLEU gains for low-resource pairs (Meta AI, 2022, arXiv:2207.04672).
- **Glot500** continued pretraining on 511 predominantly low-resource languages, about 5× XLM-R's coverage, and found that no single factor (corpus size, script, help from related languages, model capacity) explains quality on its own (ImaniGooghari et al., 2023, arXiv:2305.12182).
- **Masakhane** and similar participatory projects showed that native-speaker annotation and community evaluation are the bottleneck, not just compute.
- **The curse of multilinguality:** adding languages to one fixed-capacity model improves low-resource languages up to a point, then hurts every language because parameters are shared (Conneau et al., 2020, XLM-R, arXiv:1911.02116).
- **Annotation scarcity paradox:** evaluation for low-resource languages is often done with translated benchmarks, which measure translation artifacts as much as the language (2026 survey, arXiv:2605.19066).

Design responses:

- **Vocabulary expansion + continual pretraining** for a target language instead of full pretraining.
- **Translation-based data augmentation:** translate English instructions or labels into the target language (translate-train).
- **Cross-lingual transfer** instead of per-language models (next section).
- **Community-driven data and evaluation**, with native speakers in the loop.
- **Byte-level or character-level fallback** for scripts with no coverage, accepting the token cost.

The honest summary: low-resource is mostly a data problem that shows up as a tokenizer problem, a benchmark problem, and a safety problem.

---

## 2. Shared multilingual spaces

A multilingual encoder maps every language into one vector space. That is the whole bet: if "the cat sits on the mat" and its Hindi translation land near each other, then a classifier trained on English features can work on Hindi without ever seeing Hindi labels.

How the space is built:

- **One shared vocabulary.** mBERT uses a single WordPiece vocabulary across 104 languages (Wikipedia only); XLM-R uses a 250k SentencePiece vocabulary across 100 languages and 2.5TB of CommonCrawl.
- **One shared parameter set.** Every language goes through the same layers. There is no per-language encoder unless you add adapters.
- **Implicit alignment.** Masked language modelling alone, with no parallel data, already produces cross-lingual alignment for many pairs. XLM added translation language modelling (TLM) on parallel sentences to strengthen it; XLM-R showed MLM alone is enough at scale.
- **Language identity is still present.** The representations are not perfectly language-neutral: language-specific information survives in the residual stream, and the middle layers are usually the most language-neutral.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: separate monolingual spaces, where English, Hindi, Telugu and Arabic points for the same meaning sit apart. Right: a shared multilingual space where the same meanings form clusters across languages, so a classifier trained on English points works on the others.">
<text class="h" x="20" y="22">Monolingual vs shared space</text>
<text class="s m" x="110" y="44" text-anchor="middle">separate models</text>
<text class="s m" x="370" y="44" text-anchor="middle">one multilingual model</text>
<rect class="bx" x="20" y="56" width="180" height="180" rx="8"/>
<rect class="bxo" x="280" y="56" width="180" height="180" rx="8"/>
<circle class="bxa" cx="70" cy="100" r="14"/><text class="s" x="70" y="104" text-anchor="middle">EN</text>
<circle class="bx" cx="150" cy="140" r="14"/><text class="s" x="150" y="144" text-anchor="middle">HI</text>
<circle class="bx" cx="80" cy="190" r="14"/><text class="s" x="80" y="194" text-anchor="middle">TE</text>
<circle class="bx" cx="160" cy="100" r="14"/><text class="s" x="160" y="104" text-anchor="middle">AR</text>
<text class="s wa" x="110" y="224" text-anchor="middle">no shared coordinates</text>
<circle class="bxa" cx="330" cy="120" r="14"/><text class="s" x="330" y="124" text-anchor="middle">EN</text>
<circle class="bx" cx="356" cy="136" r="14"/><text class="s" x="356" y="140" text-anchor="middle">HI</text>
<circle class="bx" cx="318" cy="146" r="14"/><text class="s" x="318" y="150" text-anchor="middle">TE</text>
<circle class="bx" cx="344" cy="164" r="14"/><text class="s" x="344" y="168" text-anchor="middle">AR</text>
<circle class="bx" cx="404" cy="100" r="14"/><text class="s" x="404" y="104" text-anchor="middle">EN</text>
<circle class="bx" cx="430" cy="116" r="14"/><text class="s" x="430" y="120" text-anchor="middle">HI</text>
<circle class="bx" cx="392" cy="126" r="14"/><text class="s" x="392" y="130" text-anchor="middle">TE</text>
<circle class="bx" cx="418" cy="144" r="14"/><text class="s" x="418" y="148" text-anchor="middle">AR</text>
<text class="s ok" x="370" y="224" text-anchor="middle">translations cluster together</text>
<text class="s m" x="20" y="262">Clusters = different meanings. Colors = languages.</text>
<text class="s m" x="20" y="282">Transfer works when the cluster, not the language, decides the answer.</text>
</svg>
<figcaption>A shared encoder puts translations of the same meaning near each other; that is what lets a head trained on English labels fire on Hindi, Telugu or Arabic inputs.</figcaption>
</figure>

### 2.1 Cross-lingual transfer

Three ways to move a task from a high-resource source language (usually English) to a target language:

| Strategy | What you do | When it wins |
|---|---|---|
| Zero-shot transfer | Fine-tune on source labels, run on target text | No target labels, same script/family, large model |
| Translate-train | Translate the labelled source data into the target language, train on it | Translation quality is good; target labels are unavailable |
| Translate-test | Translate target inputs into the source language, predict, translate back | Strong source model, weak target model; adds latency and translation errors |

What the evidence says:

- mBERT transfers surprisingly well with no cross-lingual objective, but the gap grows with typological distance and different scripts (Pires et al., 2019, arXiv:1906.01502).
- Subword overlap helps, but it is not the main explanation for mBERT's cross-lingual ability; word order and language family matter more (K et al., 2020, arXiv:2002.11827).
- XLM-R outperforms mBERT on cross-lingual transfer benchmarks, and adding languages helps low-resource ones until capacity runs out (Conneau et al., 2020, arXiv:1911.02116).
- Translate-train usually beats zero-shot when the target language is far from the source and you have a good MT system; translate-test is strong when the target-side model is weak but the source model is strong.
- English is often the best source language even when the target is closer to another language, because the English data and model are stronger.

One caution: better tokenization improves *alignment* but not automatically *transfer*. *Alignment without Transfer* (arXiv:2611.27491) pretrained 39 one-billion-parameter models that differed only in tokenizer and found that fairer vocabulary allocation raises cross-lingual representation alignment in early-to-mid layers and increases knowledge sharing in feed-forward neurons, yet cross-lingual transfer stayed essentially unchanged. Transfer was also significantly lower for cross-script bilinguals even with fair allocation, so the script barrier is not merely a tokenizer artifact.

Practical checklist:

1. Measure the target language's token fertility first; it sets your cost and your effective context.
2. Try zero-shot first: prompt or fine-tune in the source language, evaluate in the target language.
3. If zero-shot is weak, try translate-train (cheap labels) or translate-test (cheap inputs).
4. Check script normalization and numerals before blaming the model.
5. Evaluate with native speakers or an in-language benchmark; translated benchmarks hide errors.

---

## 3. Multilingual LLMs

There are two families of "multilingual model":

- **Native multilingual:** one model pretrained on many languages with a shared vocabulary, e.g. mBERT, XLM-R, mT5, BLOOM, Aya, Qwen, Gemma.
- **Adapted monolingual:** an English model plus vocabulary expansion and continued pretraining for a target language, e.g. many Indic and African language models built on Llama or Mistral.

The big open models and their language coverage (as claimed):

| Model | Languages | Notes |
|---|---|---|
| mT5 | 101 | T5 encoder-decoder, mC4 corpus |
| BLOOM | 46 natural + 13 programming | 176B parameters, BigScience |
| XLM-R | 100 | encoder-only, 250k vocab, 2.5TB CommonCrawl |
| NLLB-200 | 200 | translation-focused, sparse MoE, Flores-200 evaluation |
| Aya | 101 (Aya-101), 23 (Aya-23) | instruction-tuned, research-first |
| Qwen | 119 (Qwen3, up from 29 in Qwen2.5) | strong EN/ZH, broad coverage |
| Gemma | wide coverage, not enumerated in the paper | Google open weights |
| Llama 3 | 8 officially supported | English-centric; many community expansions |

Coverage claims are marketing until you measure. The same model that "supports 100 languages" can be fluent in ten, usable in thirty, and unsafe in the rest.

Where multilingual quality is lost, stage by stage:

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A multilingual pipeline with the gap at each stage: tokenizer, pretraining, supervised fine-tuning, alignment, evaluation. Each box names the multilingual failure mode: more tokens, thin long-tail data, translated instructions, English preferences, translated benchmarks.">
<text class="h" x="20" y="22">Where the multilingual gap enters</text>
<defs><marker id="r353b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="14" y="40" width="80" height="34" rx="5"/><text class="s" x="54" y="61" text-anchor="middle">Tokenizer</text>
<path class="ln" d="M94,57 H106" marker-end="url(#r353b)"/>
<rect class="bx" x="108" y="40" width="80" height="34" rx="5"/><text class="s" x="148" y="61" text-anchor="middle">Pretraining</text>
<path class="ln" d="M188,57 H200" marker-end="url(#r353b)"/>
<rect class="bx" x="202" y="40" width="80" height="34" rx="5"/><text class="s" x="242" y="61" text-anchor="middle">SFT</text>
<path class="ln" d="M282,57 H294" marker-end="url(#r353b)"/>
<rect class="bx" x="296" y="40" width="80" height="34" rx="5"/><text class="s" x="336" y="61" text-anchor="middle">Alignment</text>
<path class="ln" d="M376,57 H388" marker-end="url(#r353b)"/>
<rect class="bx" x="390" y="40" width="76" height="34" rx="5"/><text class="s" x="428" y="61" text-anchor="middle">Eval</text>
<rect class="bxw" x="14" y="86" width="80" height="40" rx="5"/><text class="s" x="54" y="103" text-anchor="middle">more</text><text class="s" x="54" y="118" text-anchor="middle">tokens</text>
<rect class="bxw" x="108" y="86" width="80" height="40" rx="5"/><text class="s" x="148" y="103" text-anchor="middle">thin</text><text class="s" x="148" y="118" text-anchor="middle">long tail</text>
<rect class="bxw" x="202" y="86" width="80" height="40" rx="5"/><text class="s" x="242" y="103" text-anchor="middle">translated</text><text class="s" x="242" y="118" text-anchor="middle">instructions</text>
<rect class="bxw" x="296" y="86" width="80" height="40" rx="5"/><text class="s" x="336" y="103" text-anchor="middle">English</text><text class="s" x="336" y="118" text-anchor="middle">preferences</text>
<rect class="bxw" x="390" y="86" width="76" height="40" rx="5"/><text class="s" x="428" y="103" text-anchor="middle">translated</text><text class="s" x="428" y="118" text-anchor="middle">benchmarks</text>
<path class="gr" d="M14,146 H466"/>
<text class="s m" x="14" y="170">Each stage narrows the languages that are truly served.</text>
<text class="s m" x="14" y="190">A model can be strong in pretraining and still fail in SFT,</text>
<text class="s m" x="14" y="210">alignment, or evaluation for the same language.</text>
<text class="s m" x="14" y="234">Fix the stage that is actually broken; do not average over all of them.</text>
</svg>
<figcaption>The multilingual gap is not one bug: tokenization, data, instruction tuning, preference tuning and evaluation each lose a different set of languages.</figcaption>
</figure>

### 3.1 Multilingual instruction tuning

Instruction tuning teaches a pretrained model to follow requests. For multilingual models the hard part is the data:

- **Translate English instruction data.** Bactrian-X (Li et al., 2023, arXiv:2305.15011) translated Alpaca and Dolly instruction sets into 52 languages with GPT-3.5, giving about 3.4M instruction-response pairs and a reproducible LoRA recipe. Cheap, broad, but inherits translation artifacts and English task phrasing.
- **Collect native instructions.** Aya (Üstün et al., 2024) built a human-curated instruction dataset in 65 languages and a 513M-instance collection across 114 languages (arXiv:2402.06619), then trained Aya-101, a 13B model that follows instructions in 101 languages (arXiv:2402.07827). Expensive, but the phrasing is natural.
- **Hybrid + synthetic.** Generate instructions from documents in each language, then filter by quality or preference models.
- **Align with preference data.** RLHF/DPO data is overwhelmingly English; reward models transfer across languages imperfectly (arXiv:2410.18027 on cross-lingual reward model transfer).

What tends to happen:

- Multilingual instruction models are usually best in English and the top few pretraining languages.
- Translated instruction data improves following in the target language but can make outputs sound translated.
- Safety refusals are weaker in non-English and code-mixed inputs; the model may comply in Hindi with a request it refuses in English.
- More languages in SFT can dilute quality per language unless the data is balanced.

A practical recipe:

1. Start from a model with real pretraining coverage in your languages.
2. Mix native and translated instructions; keep English data so general ability does not regress.
3. Evaluate per language, with native speakers for a sample.
4. Red-team safety in the target languages and scripts, including romanized and code-mixed forms.
5. Report per-language numbers, not one average.

The asymmetry keeps showing up in recent work: FirmSafeEval (arXiv:2612.25178) reports inconsistent safety behavior across languages; CulturaVerse (arXiv:2612.01116) builds culturally aware multilingual jailbreaks; and Dromedario 3 (arXiv:2612.26382) exists because almost no Italian instruction data did, so it localizes the English Tülu 3 SFT set into about 630K Italian instruction-response pairs. Most languages get their instruction data by translation, and that is exactly what shows in their behavior.

### 3.2 Translation systems, evaluation and deployment

**Translation.** NLLB-200 pushed coverage to 202 languages with a sparse MoE and large gains on low-resource pairs (arXiv:2207.04672). LLMs now translate competitively in the high-resource direction, but quality drops with fertility and with low-resource pairs. Metrics: BLEU (n-gram precision), chrF (character n-grams, better for morphology), COMET (learned, better correlated with humans). FLORES-200 is the standard parallel evaluation set.

**Evaluation.** Useful multilingual benchmarks:

- **FLORES-200** (translation, 200 languages)
- **Belebele** (reading comprehension, 122 languages)
- **MGSM** (math word problems, 10 languages)
- **MMMLU** (MMLU translated into 14 languages)
- **XNLI** (natural language inference, 15 languages)
- **M3Exam** (multi-lingual, multi-level, multi-subject exams)

Watch for **contamination**: translated benchmarks are built from public English sets, and models may have seen the English original. A model that scores well only because it memorized the English MMLU row is not evaluating its Hindi.

**Deployment patterns.**

- **Route by language.** Detect the language, then pick a model, prompt, and token budget. Do not let a weak LID silently route a mixed message.
- **Budget tokens, not characters.** `max_tokens` and context limits are token counts; multiply your English estimate by the measured fertility.
- **Normalize text.** NFC/NFD, Arabic presentation forms, zero-width joiners, and digits (Arabic-Indic vs ASCII).
- **Handle direction.** Right-to-left scripts need `dir="rtl"` in the UI and bidi-safe formatting in prompts.
- **Retrieve multilingually.** Use a multilingual embedding model (e.g., BGE-M3, LaBSE, SONAR) or translate the query; cross-lingual retrieval fails silently otherwise.
- **Localize the product, not just the prompt.** Dates, numbers, names, currency, honorifics.
- **Monitor per language.** Aggregate metrics hide a language that broke.
- **Fallback.** If the target language is weak, offer an English response or translate from English rather than hallucinating fluency.

---

## 4. Numbers to remember

| Number | What it is | Source |
|---|---|---|
| up to 15× | token-length difference between languages for the same text | Petrov et al., 2023 (arXiv:2305.15425) |
| 11.7× | Burmese vs English tokens in my FLORES measurement (cl100k) | measured here |
| 3.2× | Burmese vs English with o200k | measured here |
| 9 bytes | UTF-8 size of the Devanagari syllable मैं (3 chars × 3 bytes) | measured here |
| 63.3% | share of most-downloaded HF text-gen models whose word regex is letters-only | Regmi et al., 2026 (arXiv:2608.26449) |
| 100 / 104 | languages in XLM-R / mBERT | Conneau et al., 2020; Devlin et al., 2019 |
| 101 | languages in mT5 and Aya-101 | Xue et al., 2021; Üstün et al., 2024 |
| 200 | languages covered by NLLB-200 and Flores-200 (40,000+ translation directions evaluated) | NLLB Team, 2022 (arXiv:2207.04672) |
| 52 | languages in Bactrian-X instruction data | Li et al., 2023 (arXiv:2305.15011) |

## 5. What I would check next

- Re-run the fertility measurement on my own traffic (support tickets, chats) per language, not just FLORES.
- Test whether a language-specific prompt ("Answer in Telugu") changes token cost or only output language.
- Compare a multilingual embedding model vs query translation on a cross-lingual retrieval set.
- Check refusal consistency: the same harmful request in English, Hindi, and Hinglish.
- Read the tokenizer's vocabulary allocation: which languages own how many tokens.

## 6. Sources

Primary sources read for this report (arXiv unless noted):

- Petrov, La Malfa, Torr, Bibi. *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS 2023. arXiv:2305.15425.
- Rust, Pfeiffer, Vulić, Ruder, Gurevych. *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models.* ACL 2021. arXiv:2012.15613.
- Regmi, Pudasaini, Pun. *Vowel Signs Are Not Letters: A Pre-tokenization Ceiling on Multilingual Tokenizer Fertility.* arXiv:2608.26449.
- *Beyond Fertility: Analyzing STRR as a Metric for Multilingual Tokenization Evaluation.* arXiv:2510.09947.
- *MUTANT: A Recipe for Multilingual Tokenizer Design.* arXiv:2511.03237.
- *The Tokenizer Tax: Quantifying and Explaining the Cross-Lingual Cost of Subword Tokenization for Indian Languages.* arXiv:2607.24276.
- *Removable and Irreducible: A Token-Cost Ledger for the Multilingual Tokenization Tax.* arXiv:2609.00378.
- *The Language Energy Tax: Tokenization, Prompt Language, and Inference Cost in Multilingual LLMs.* arXiv:2612.18774.
- *Universal Byte-Level Encoding: UTF-8/UTF-16 Routing to Reduce Cross-Script Token-Budget Disparities.* arXiv:2610.01984.
- *Output Language Confusion under Multilingual Prompt Contamination.* arXiv:2610.02926.
- *Alignment without Transfer: Tokenization Impacts Cross-lingual Representations during Multilingual Language Model Pretraining.* arXiv:2611.27491.
- *FirmSafeEval: A Framework for Inconsistency Reporting in Multilingual Safety Evaluations.* arXiv:2612.25178.
- *CulturaVerse: Culturally-Aware Multilingual Jailbreak Attacks on Large Language Models.* arXiv:2612.01116.
- *Dromedario 3: Localizing the Tülu 3 Dataset into Italian.* arXiv:2612.26382.
- *MoTo: Mixture of Tokenizers Towards Fair Multilingual Language Modeling.* arXiv:2611.11027.
- Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* arXiv:1810.04805 (mBERT covers 104 languages).
- Conneau et al. *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-R). arXiv:1911.02116.
- Pires, Schlinger, Garrette. *How Multilingual is Multilingual BERT?* arXiv:1906.01502.
- K, Jones, He, Wolf. *Cross-lingual Ability of Multilingual BERT: An Empirical Study.* arXiv:2002.11827.
- Lample, Conneau. *Cross-lingual Language Model Pretraining* (XLM). arXiv:1901.07291.
- Xue et al. *mT5: A massively multilingual pre-trained text-to-text transformer.* arXiv:2010.11934.
- BigScience Workshop. *BLOOM: A 176B-Parameter Open-Access Multilingual Language Model.* arXiv:2211.05100.
- NLLB Team. *No Language Left Behind: Scaling Human-Centered Machine Translation.* arXiv:2207.04672.
- Üstün et al. *Aya Dataset: An Open-Access Collection for Multilingual Instruction Tuning.* arXiv:2402.06619.
- Üstün et al. *Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model.* arXiv:2402.07827.
- Li et al. *Bactrian-X: Multilingual Replicable Instruction-Following Models with Low-Rank Adaptation.* arXiv:2305.15011.
- ImaniGooghari et al. *Glot500: Scaling Multilingual Corpora and Language Models to 500 Languages.* arXiv:2305.12182.
- Bandarkar et al. *The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants.* arXiv:2308.16884.
- Shi et al. *Language Models are Multilingual Chain-of-Thought Reasoners* (MGSM). arXiv:2210.03057.
- Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388.
- Gemma Team. *Gemma 3 Technical Report.* arXiv:2503.19786.
- Kudo, Richardson. *SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing.* arXiv:1808.06631.
- Sennrich, Haddow, Birch. *Neural Machine Translation of Rare Words with Subword Units* (BPE). arXiv:1508.07909.
- Kudo. *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates.* arXiv:1804.10959.
- Hugging Face. *Tokenization algorithms* (transformers docs): BPE, byte-level BPE, Unigram, SentencePiece, WordPiece.
- Google. *SentencePiece README* (GitHub): language-independent, whitespace as ▁, lossless detokenization, subword regularization.
- *Fertility measurement* in this report: my own run with tiktoken on FLORES-200 devtest (first 50 sentences per language).
