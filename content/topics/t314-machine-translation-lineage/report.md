# 314 — Machine translation lineage

**Part:** 08 NLP & Applications › Generation and Machine Translation
**Status:** done
**Started:** 2026-12-22
**Method:** primary papers and WMT reports -> cross-check -> notes -> report

## The original sequence problem

Machine translation (MT) is the task of turning a sentence in one language into a sentence in another that means the same thing. It is the original sequence-to-sequence problem, older than the term: input and output are both variable-length sequences, their lengths differ, their word orders differ, and there is no one-to-one map between the tokens.

A translation is not a substitution cipher. One source word can become several target words or none, articles appear and disappear, morphology changes, and the same source word means different things in different sentences. Every era of MT is an answer to three questions:

1. **What is the unit?** Word, phrase, sentence, subword token, or the whole document?
2. **What is the model?** Hand-written rules, a count-based probabilistic model, one neural network, or a general-purpose LLM?
3. **Where does the knowledge come from?** Linguists, parallel corpora, or pretraining on everything?

That is why MT keeps returning as the driving benchmark of NLP: the IBM alignment models, phrase-based SMT, attention, the Transformer and now LLM prompting all grew up on translation.

## 1. Before statistics: rules, the 1954 demo, and ALPAC

Warren Weaver's 1949 memorandum framed translation as a decoding problem, in the spirit of information theory and wartime code-breaking. The 1954 Georgetown–IBM demonstration translated more than sixty carefully selected Russian sentences into English with a 250-item vocabulary and six grammar rules, mostly in chemistry. It was a toy, but it created the impression that MT was a few years away.

Yehoshua Bar-Hillel punctured that: "Little John was looking for his toy box. Finally he found it. The box was in the pen." A human knows *pen* is a playpen here; a machine without a universal encyclopedia cannot. The 1966 ALPAC report concluded that MT was slower, less accurate and more expensive than human translation, and US funding collapsed.

Rule-based MT (RBMT) survived in three shapes: **direct** (source-to-target substitutions), **transfer** (parse the source, transfer a syntactic structure), and **interlingua** (a language-neutral meaning representation, then generate). Systems such as SYSTRAN and the METEO weather-forecast translator were deployed for decades. The lesson was structural: rules encode knowledge well, but every ambiguity needs a new rule and the rule set never covers real text.

## 2. Word-based SMT and the noisy channel (1993)

IBM's Candide project, trained on the Canadian Hansard (English–French parliamentary proceedings), turned translation into parameter estimation. Brown et al. (1993) described **five statistical models of the translation process** and an EM algorithm to estimate their parameters from sentence-aligned corpora:

- **Model 1:** every source word may align to every target word with a uniform alignment probability; only lexical translation probabilities are learned.
- **Model 2:** adds an absolute alignment position distribution.
- **Model 3:** adds fertility (one word may produce several) and the NULL word (a source word may produce nothing).
- **Model 4:** replaces absolute positions with relative alignment, so word order is modelled locally.
- **Model 5:** fixes deficiencies of Model 4 so that all alignment configurations are reachable.

The generative story is the **noisy channel**:

```text
best translation = argmax_e P(e | f) = argmax_e P(f | e) · P(e)
                                          translation model   language model
```

`P(f|e)` is learned from parallel data by EM; `P(e)` is an n-gram language model learned from any target text, which supplies fluency. Word-based SMT was a real advance: knowledge came from data, and the approach was largely language-independent. But it translates one word at a time, so it cannot capture multi-word translations, and its reordering is weak.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Word alignment inside a noisy-channel decoder: a source sentence is aligned to a target sentence, the translation model scores the alignment and the language model scores the target, and the decoder searches for the best target sentence.">
<defs><marker id="t314a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t314a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The noisy channel, word by word</text>
<text class="s m" x="20" y="52">source f (French)</text>
<rect class="bx" x="20" y="60" width="90" height="30" rx="4"/><text class="mono" x="65" y="80.3" text-anchor="middle">le</text>
<rect class="bx" x="120" y="60" width="90" height="30" rx="4"/><text class="mono" x="165" y="80.3" text-anchor="middle">chat</text>
<rect class="bx" x="220" y="60" width="90" height="30" rx="4"/><text class="mono" x="265" y="80.3" text-anchor="middle">dort</text>
<text class="s m" x="20" y="132">target e (English)</text>
<rect class="bxa" x="20" y="140" width="90" height="30" rx="4"/><text class="mono" x="65" y="160.3" text-anchor="middle">the</text>
<rect class="bxa" x="120" y="140" width="90" height="30" rx="4"/><text class="mono" x="165" y="160.3" text-anchor="middle">cat</text>
<rect class="bxa" x="220" y="140" width="90" height="30" rx="4"/><text class="mono" x="265" y="160.3" text-anchor="middle">sleeps</text>
<path class="la" d="M65,90 V138" marker-end="url(#t314a2)"/>
<path class="la" d="M165,90 V138" marker-end="url(#t314a2)"/>
<path class="la" d="M265,90 V138" marker-end="url(#t314a2)"/>
<text class="s ac" x="330" y="104">alignment a</text>
<text class="s ac" x="330" y="120">P(f, a | e)</text>
<rect class="bxo" x="330" y="140" width="130" height="30" rx="4"/><text class="s" x="395" y="160.3" text-anchor="middle">P(e): 5-gram LM</text>
<path class="ln" d="M310,155 H328" marker-end="url(#t314a1)"/>
<text class="h" x="20" y="218">decoder</text>
<path class="ln dash" d="M20,232 H460"/>
<text class="mono" x="20" y="252">argmax_e  log P(f|e) + log P(e)</text>
<text class="s m" x="20" y="276">No exact search over all sentences: the decoder prunes with a stack or beam.</text>
</svg>
<figcaption>Word-based SMT: the translation model scores word links, the language model scores fluency, and the decoder searches for the best target sentence.</figcaption>
</figure>

## 3. Phrase-based SMT (2003): the pre-neural standard

Koehn, Och and Marcu (2003, HLT-NAACL) changed the unit from the word to the **phrase**. Phrases are not linguistic constituents; they are any contiguous source span consistently aligned to a contiguous target span. The pipeline was:

1. **Align** the sentence pairs with word-based models (GIZA++, Och and Ney 2003), in both directions.
2. **Symmetricise** the two alignments with a heuristic such as grow-diag-final-and.
3. **Extract** every phrase pair consistent with the alignment: all source words in the span align only inside the span, and all target words align only inside it.
4. **Score** each phrase pair, typically by relative frequency `P(f|e) = count(f,e)/count(e)` in both directions plus lexical weighting from the word alignments.
5. **Decode** with beam search, scoring partial translations:

```text
score(e) = LM(e) + w1·log P(f|e) + w2·log P(e|f) + w3·distortion + w4·word penalty
```

This is a **log-linear model**: features multiplied in probability space, weights tuned on a development set (MERT or similar). The n-gram language model is what makes the output fluent, and the phrase table is what makes it locally accurate.

Koehn et al. found that short phrases (up to three words) were enough, that restricting phrases to syntactic constituents hurt, and that heuristic phrase extraction from word alignments beat more principled phrase-alignment methods. **Moses** (Koehn et al. 2007) made the whole pipeline open source, and phrase-based SMT became the WMT standard for a decade. Google Translate ran on phrase-based SMT from 2006 until it switched to neural MT in 2016.

Its ceiling was architectural: phrases are translated independently, reordering is a local penalty rather than a learned plan, dozens of hand-designed features must be tuned, and morphology, idioms and long-range dependencies fall between the phrases.

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Phrase-based SMT pipeline: a parallel corpus is word-aligned, phrase pairs are extracted into a phrase table, an n-gram language model is trained on target text, and a beam-search decoder combines them into the translation.">
<defs><marker id="t314b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Phrase-based SMT: the pipeline</text>
<rect class="bx" x="20" y="44" width="130" height="40" rx="5"/>
<text class="s" x="85" y="69" text-anchor="middle">parallel corpus</text>
<path class="ln" d="M150,64 H186" marker-end="url(#t314b1)"/>
<rect class="bx" x="190" y="44" width="130" height="40" rx="5"/>
<text class="s" x="255" y="62" text-anchor="middle">word alignment</text>
<text class="s m" x="255" y="78" text-anchor="middle">GIZA++</text>
<path class="ln" d="M320,64 H356" marker-end="url(#t314b1)"/>
<rect class="bx" x="360" y="44" width="120" height="40" rx="5"/>
<text class="s" x="420" y="69" text-anchor="middle">phrase pairs</text>
<path class="ln" d="M420,84 V116 H110 V140" marker-end="url(#t314b1)"/>
<path class="ln" d="M420,84 V116 H360 V140" marker-end="url(#t314b1)"/>
<rect class="bxa" x="20" y="144" width="180" height="44" rx="5"/>
<text class="s" x="110" y="162" text-anchor="middle">phrase table</text>
<text class="s m" x="110" y="178" text-anchor="middle">P(f|e), P(e|f), lexical</text>
<rect class="bxa" x="280" y="144" width="160" height="44" rx="5"/>
<text class="s" x="360" y="162" text-anchor="middle">n-gram language model</text>
<text class="s m" x="360" y="178" text-anchor="middle">trained on target text</text>
<path class="ln" d="M110,188 V216 H226" marker-end="url(#t314b1)"/>
<path class="ln" d="M360,188 V216 H266" marker-end="url(#t314b1)"/>
<rect class="bxo" x="176" y="220" width="140" height="40" rx="5"/>
<text class="s" x="246" y="238" text-anchor="middle">beam-search decoder</text>
<text class="s m" x="246" y="254" text-anchor="middle">argmax Σ λᵢ fᵢ</text>
<path class="ln" d="M246,260 V276" marker-end="url(#t314b1)"/>
<text class="mono ok" x="250" y="292">the cat sleeps</text>
</svg>
<figcaption>Alignment produces phrases, phrases plus a language model are scored by the decoder, and beam search returns the best target sentence.</figcaption>
</figure>

## 4. Seq2seq + attention NMT (2014–15): one encoder-decoder network

Neural MT replaced the feature pipeline with a single network trained end to end.

- **Cho et al. (2014)** introduced the RNN Encoder–Decoder (two RNNs, one encoding a phrase into a vector, one decoding it) and used its scores as an extra feature in SMT.
- **Sutskever et al. (2014)** trained a multilayered LSTM to map the source sentence to a fixed vector and another LSTM to decode the target. On WMT'14 English→French they reported **34.8 BLEU** for the LSTM against **33.3** for the phrase-based SMT baseline, and 36.5 when reranking SMT's 1000-best list. They also found that reversing the source sentence helped, by shortening the dependency path.
- **Bahdanau et al. (2015)** named the flaw: a single fixed-length vector is a **bottleneck**. Their fix is **attention**: at each decoder step, score every encoder state, softmax the scores into weights, and take a weighted sum as the context vector. The decoder can look back at the source instead of relying on one summary. They reached phrase-based SMT quality on English→French and their soft alignments matched intuition. **Luong et al. (2015)** compared global and local attention and reported 5.0 BLEU over a non-attentional system, with 25.9 BLEU on WMT'15 English→German.

Two more pieces made NMT production-ready:

- **Subword units.** A fixed word vocabulary cannot cover open vocabulary. Sennrich et al. (2016) applied byte-pair encoding (BPE) to rare and unknown words, gaining 1.1 BLEU on WMT'15 English→German and 1.3 on English→Russian; Google's GNMT used wordpieces in parallel.
- **Scale and engineering.** GNMT (Wu et al. 2016) used 8 encoder and 8 decoder LSTM layers with attention, wordpieces, and beam search with length normalisation and a coverage penalty. Google reported a 60% average error reduction against its phrase-based production system in a human side-by-side evaluation.

NMT's wins were fluency, a single loss, and no feature engineering. Its new problems were hallucination and omission, rare-word handling, unstable training, and slow left-to-right inference.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top panel: in 2014 the encoder squeezed the whole source sentence into one fixed vector before the decoder. Bottom panel: in 2015 the decoder attends to every encoder state with weights, so no single vector has to carry everything.">
<defs><marker id="t314c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t314c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="t314c3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">2014: one fixed vector</text>
<rect class="bx" x="20" y="42" width="56" height="30" rx="4"/><text class="s" x="48" y="61.3" text-anchor="middle">h1</text>
<rect class="bx" x="84" y="42" width="56" height="30" rx="4"/><text class="s" x="112" y="61.3" text-anchor="middle">h2</text>
<rect class="bx" x="148" y="42" width="56" height="30" rx="4"/><text class="s" x="176" y="61.3" text-anchor="middle">h3</text>
<rect class="bx" x="212" y="42" width="56" height="30" rx="4"/><text class="s" x="240" y="61.3" text-anchor="middle">h4</text>
<path class="ln" d="M48,72 V96 H270" marker-end="url(#t314c1)"/>
<path class="ln" d="M112,72 V96 H270" marker-end="url(#t314c1)"/>
<path class="ln" d="M176,72 V96 H270" marker-end="url(#t314c1)"/>
<path class="ln" d="M240,72 V96 H270" marker-end="url(#t314c1)"/>
<rect class="bxw" x="272" y="84" width="56" height="30" rx="4"/><text class="mono" x="300" y="103.3" text-anchor="middle">c</text>
<path class="lw" d="M328,99 H358" marker-end="url(#t314c2)"/>
<rect class="bx" x="360" y="84" width="100" height="30" rx="4"/><text class="s" x="410" y="103.3" text-anchor="middle">decoder</text>
<text class="s wa" x="20" y="132">all source information passes through one vector</text>
<path class="gr" d="M20,150 H460"/>
<text class="h" x="20" y="176">2015: attention</text>
<rect class="bx" x="20" y="196" width="56" height="30" rx="4"/><text class="s" x="48" y="215.3" text-anchor="middle">h1</text>
<rect class="bx" x="84" y="196" width="56" height="30" rx="4"/><text class="s" x="112" y="215.3" text-anchor="middle">h2</text>
<rect class="bx" x="148" y="196" width="56" height="30" rx="4"/><text class="s" x="176" y="215.3" text-anchor="middle">h3</text>
<rect class="bx" x="212" y="196" width="56" height="30" rx="4"/><text class="s" x="240" y="215.3" text-anchor="middle">h4</text>
<path class="la" d="M48,196 L350,228" marker-end="url(#t314c3)"/>
<path class="la" d="M112,196 L350,232" marker-end="url(#t314c3)"/>
<path class="la" d="M176,196 L350,236" marker-end="url(#t314c3)"/>
<path class="la" d="M240,196 L350,240" marker-end="url(#t314c3)"/>
<text class="s ac" x="120" y="252">weights: 0.10</text>
<text class="s ac" x="200" y="266">0.20</text>
<text class="s ac" x="260" y="280">0.30</text>
<text class="s ac" x="320" y="294">0.40</text>
<rect class="bx" x="352" y="212" width="108" height="34" rx="4"/><text class="s" x="406" y="233.3" text-anchor="middle">decoder step</text>
<path class="la dash" d="M352,236 H266"/>
<text class="s m" x="20" y="314">the context vector is a fresh weighted mix at every step</text>
</svg>
<figcaption>Attention removes the fixed-vector bottleneck: the decoder reads a weighted mix of all encoder states, different at each step.</figcaption>
</figure>

## 5. Transformer NMT (2017): attention only

Vaswani et al. (2017) removed recurrence entirely. The Transformer is an encoder–decoder made of **multi-head self-attention**, position-wise feed-forward layers, residual connections, layer normalisation, and positional encodings (attention alone is order-blind). Cross-attention lets the decoder read the encoder, and causal masking stops it from seeing the future.

On WMT'14 it reached **28.4 BLEU English→German** (over 2 BLEU above the previous best, including ensembles) and **41.8 BLEU English→French** as a single model, trained in **3.5 days on eight GPUs**. The deeper win was parallelism: every position is processed at once during training, unlike an RNN, so the architecture scaled with data and compute.

From 2017 to about 2022 the Transformer was the **specialist MT default**. The tooling matured around it (fairseq, Marian, OpenNMT, Tensor2Tensor), WMT systems were Transformer encoders-decoders trained on parallel data, and production providers moved to NMT. Research shifted to multilingual models, document-level context, low-resource transfer, quality estimation, and constrained/terminology-aware decoding.

## 6. Multilingual models: one model, many languages

A single model can serve many directions, which matters because most language pairs have little data.

- **Johnson et al. (2017)** prepended a target-language token to the source (`<2fr>`) and shared one wordpiece vocabulary across languages, with no architecture change. One model handled up to twelve production pairs, and it could translate pairs never seen in training: **zero-shot translation**, evidence of an implicit interlingua-like representation (with off-target output as a known failure).
- **mBART (2020)** pretrained a full encoder–decoder with a denoising objective on monolingual text in 25 languages, then fine-tuned for translation; gains were up to 12 BLEU in low-resource settings.
- **mT5 (2021)** scaled the text-to-text recipe to 101 languages.
- **M2M-100 (2020)** trained direct many-to-many translation over 100 languages rather than pivoting through English, gaining more than 10 BLEU on non-English directions.
- **NLLB-200 (2022)** pushed to 200 languages, evaluated over 40,000 translation directions on FLORES-200 with human evaluation and a toxicity benchmark, using a sparsely gated mixture-of-experts model. It reported a 44% BLEU improvement over the previous state of the art and open-sourced the models.

The trade-offs are consistent: one model shares capacity across languages (the "curse of multilinguality"), low-resource languages ride on high-resource ones but can be diluted, tokenizers must be balanced across scripts, and models sometimes emit the wrong language. Language tags, data balancing, adapters and mixture-of-experts are the standard countermeasures.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="One multilingual model with a shared vocabulary serves many directions. A target-language token on the input selects the output language, and a dashed path shows zero-shot translation between a pair never trained directly.">
<defs><marker id="t314d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t314d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One model, many directions</text>
<rect class="bxa" x="180" y="40" width="120" height="200" rx="6"/>
<text class="s" x="240" y="66" text-anchor="middle">shared</text>
<text class="s" x="240" y="82" text-anchor="middle">encoder–decoder</text>
<text class="s m" x="240" y="102" text-anchor="middle">+ shared vocab</text>
<rect class="bx" x="20" y="52" width="130" height="30" rx="4"/><text class="mono" x="85" y="71.3" text-anchor="middle">hello &lt;2fr&gt;</text>
<path class="ln" d="M150,67 H176" marker-end="url(#t314d1)"/>
<rect class="bxo" x="330" y="52" width="130" height="30" rx="4"/><text class="mono" x="395" y="71.3" text-anchor="middle">bonjour</text>
<path class="ln" d="M300,67 H326" marker-end="url(#t314d1)"/>
<rect class="bx" x="20" y="125" width="130" height="30" rx="4"/><text class="mono" x="85" y="144.3" text-anchor="middle">hello &lt;2de&gt;</text>
<path class="ln" d="M150,140 H176" marker-end="url(#t314d1)"/>
<rect class="bxo" x="330" y="125" width="130" height="30" rx="4"/><text class="mono" x="395" y="144.3" text-anchor="middle">hallo</text>
<path class="ln" d="M300,140 H326" marker-end="url(#t314d1)"/>
<rect class="bx" x="20" y="198" width="130" height="30" rx="4"/><text class="mono" x="85" y="217.3" text-anchor="middle">bonjour &lt;2de&gt;</text>
<path class="la dash" d="M150,213 H176" marker-end="url(#t314d2)"/>
<rect class="bxo" x="330" y="198" width="130" height="30" rx="4"/><text class="mono" x="395" y="217.3" text-anchor="middle">hallo</text>
<path class="la dash" d="M300,213 H326" marker-end="url(#t314d2)"/>
<text class="s ac" x="330" y="248">zero-shot: fr→de never trained</text>
<text class="s m" x="20" y="248">the tag tells the decoder</text>
<text class="s m" x="20" y="262">which language to write</text>
</svg>
<figcaption>A target-language tag turns one network into many translators; dashed paths are directions the model never saw as parallel data.</figcaption>
</figure>

## 7. General-purpose LLMs (2023–)

Decoder-only LLMs translate by prompting: an instruction, the source text, optionally a glossary or document context, and the target language. There is no MT-specific architecture and often no MT-specific training data.

What they add over specialist NMT:

- **Context and instructions.** Whole documents, terminology lists, style and register ("formal", "for children"), and format preservation in one prompt.
- **Zero-shot breadth.** A pretrained model has seen many languages and domains, which helps long-tail pairs with no parallel data.
- **One model for many tasks.** Translation, summarisation, post-editing and evaluation come from the same weights.

What they still cost:

- **Latency and price.** A large model per sentence is far more expensive than a small NMT model. In the WMT25 preliminary ranking, Gemini 2.5 Pro's reasoning was left on and produced 6.6 times more output tokens, making it the most expensive system evaluated.
- **Hallucination and omission.** LLMs can add content, drop sentences or translate into the wrong language, especially with long inputs.
- **Reproducibility.** Hosted models change without notice, so a benchmark result is tied to a version.
- **Long-tail quality.** Low-resource languages remain hard for everyone; the WMT25 findings single out Maasai and Egyptian Arabic.

### What WMT25 actually found

WMT25 (2025) evaluated the General MT task on **30 language pairs**, with human evaluation (ESA, plus MQM for two pairs) on half of them. **60 systems** were compared: 36 submitted by participants and 24 collected from LLMs and online providers.

- **Gemini 2.5 Pro was the best system overall**, in the top cluster for **14** of the 15 human-evaluated language pairs. **GPT-4.1** was the other general-purpose LLM near the top and served as one of the automatic judges.
- **Shy-hunyuan-MT**, a constrained 7B system, was the best constrained model, in the winning cluster for 11 pairs in its category, and placed first in the automatic rankings for all but one pair. Human evaluation then put it considerably lower: a clear case of automatic metrics favouring systems optimised for them (MBR, quality-estimation reranking).
- Human references were in the winning cluster for only **6 of 15** language pairs, a reminder that references are not automatically gold.
- The **speech** domain was hardest (ASR noise) and **literary** text easiest.

So the accurate statement is not "LLMs lead everything". It is: **general-purpose LLMs are now competitive at the top of the field, with Gemini 2.5 Pro leading WMT25's human evaluation overall, while specialist constrained systems still win many pairs and top the automatic rankings.** The 2025 findings paper's title, "Time to Stop Evaluating on Easy Test Sets", captures the other shift: benchmark difficulty, not just model quality, is now a design problem.

The practical picture in 2026 is hybrid. Specialist MT remains attractive for high-volume, low-latency, low-resource or terminology-heavy workloads; LLMs win on context, style, document-level coherence and low-resource breadth; LLMs are also widely used as evaluators and rerankers for MT.

## 8. Parallel corpora and the training data

Every era above is fed by the same raw material: **parallel text**, a source document and its translation, aligned at the document, sentence or word level.

Landmark resources:

- **Canadian Hansard** (English–French parliamentary proceedings): the corpus behind IBM's models (Brown et al. 1993).
- **Europarl** (Koehn 2005): European Parliament proceedings, sentence-aligned with the Church–Gale algorithm. Release v7 covers **21 languages** and about **60 million words per language**.
- **United Nations parallel corpus**: six official UN languages, document-aligned; Google used UN data at scale in the 2000s.
- **OPUS** (Tiedemann 2012): an open aggregation of many parallel corpora (subtitles, EU law, Wikipedia, TED, religious texts and more), the standard place to find data for a new pair.
- **WMT news and web data, ParaCrawl/Common Crawl mining**: large, noisy, web-mined pairs for the shared tasks.
- **FLORES-200**: the 200-language evaluation benchmark used by NLLB and many others.

The data pipeline matters as much as the corpus:

1. **Sentence alignment** (Gale and Church 1993): match sentences by length statistics when the document structure is unreliable.
2. **Word alignment** (IBM models, HMM, GIZA++, fast_align): needed for phrase extraction and for analysis.
3. **Filtering**: language identification, length-ratio and punctuation checks, deduplication, removing boilerplate and non-original translations.
4. **Augmentation**: back-translation (translate monolingual target text into the source with a reverse model and add the synthetic pair) gave +2.8 to +3.7 BLEU on WMT'15 English↔German in Sennrich et al. (2016), and remains the standard low-resource trick.

The asymmetry is the central fact: English–French has billions of tokens, while thousands of languages have almost nothing. That asymmetry explains multilingual models, transfer learning, data mining and the continuing value of human-translated evaluation sets.

## 9. Measuring translation: BLEU, METEOR, chrF, COMET

Human evaluation is the ground truth, but it is slow and expensive, so MT has always needed automatic proxies.

- **BLEU** (Papineni et al. 2002): modified n-gram precision for 1- to 4-grams, clipped by the maximum count in the references, geometric mean, multiplied by an exponential **brevity penalty** so a short output cannot win on precision alone. It is corpus-level, cheap, language-independent and was the first metric to be strongly adopted. Its weaknesses are equally famous: it rewards surface overlap, ignores recall and word order, depends heavily on tokenisation and reference count, and can rank a wrong-but-fluent translation highly. Post (2018) showed that different BLEU configurations differ by as much as 1.8 points and proposed **sacreBLEU** to standardise the scheme.
- **METEOR** (Banerjee and Lavie 2005): unigram precision and recall, combined by a harmonic mean that weights recall more, with a fragmentation penalty for word order. Matching goes beyond exact forms to stems and WordNet synonyms. It correlates better with human judgement at the segment level.
- **TER** (Snover et al. 2006): translation edit rate, the number of edits (insert, delete, substitute, shift) needed to turn the output into the reference, a proxy for post-editing effort.
- **chrF** (Popović 2015): character n-gram F-score, with 6-grams best; `chrF` is F1, `chrF3` weights recall three times more. It needs no tokeniser and handles morphology-rich languages well; `chrF++` adds word n-grams.
- **COMET** (Rei et al. 2020): a neural metric. It encodes the source, the hypothesis and the reference with cross-lingual pretrained models, and predicts a quality score trained on human judgements (Direct Assessment, HTER, MQM). It reached state of the art in correlation with humans on the WMT 2019 metrics task. The cost is that it is a learned model: it inherits the biases of its training judgements, needs a reference, and can be gamed by fluent output that resembles high-scoring references.

No metric sees meaning directly. BLEU and chrF see string overlap; METEOR sees a little more; COMET sees a learned approximation of human preference. This is why WMT keeps human evaluation as the final arbiter and why MQM and ESA error-span protocols matter.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A ladder of translation metrics: BLEU and chrF compare strings only, METEOR adds stems and synonyms, TER measures edit effort, and COMET is a neural model trained on human judgments. The arrow shows increasing correlation with human judgement but also less transparency.">
<defs><marker id="t314e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What each metric can see</text>
<rect class="bx" x="20" y="40" width="96" height="30" rx="4"/><text class="mono" x="68" y="59.3" text-anchor="middle">BLEU</text>
<text class="s" x="128" y="59.3">n-gram precision + brevity penalty; corpus level</text>
<rect class="bx" x="20" y="82" width="96" height="30" rx="4"/><text class="mono" x="68" y="101.3" text-anchor="middle">chrF</text>
<text class="s" x="128" y="101.3">character n-gram F-score; no tokeniser needed</text>
<rect class="bx" x="20" y="124" width="96" height="30" rx="4"/><text class="mono" x="68" y="143.3" text-anchor="middle">METEOR</text>
<text class="s" x="128" y="143.3">unigrams + stems + synonyms, recall weighted</text>
<rect class="bx" x="20" y="166" width="96" height="30" rx="4"/><text class="mono" x="68" y="185.3" text-anchor="middle">TER</text>
<text class="s" x="128" y="185.3">edit distance to the reference: post-edit effort</text>
<rect class="bxa" x="20" y="208" width="96" height="30" rx="4"/><text class="mono" x="68" y="227.3" text-anchor="middle">COMET</text>
<text class="s" x="128" y="227.3">neural: source + hypothesis + reference -> score</text>
<path class="la" d="M30,258 H450" marker-end="url(#t314e1)"/>
<text class="s m" x="30" y="280">string overlap</text>
<text class="s m" x="360" y="280">learned human preference</text>
<text class="s wa" x="180" y="280">more correlation, less transparency</text>
</svg>
<figcaption>Metrics form a ladder from exact string matching to learned human preference; each rung trades transparency for correlation.</figcaption>
</figure>

## 10. The lineage in one table

| Era | Unit | Model | Knowledge from | What it fixed | What it left |
|---|---|---|---|---|---|
| Rules, 1950s–80s | Word / syntax tree | Hand-written rules | Linguists | Explicit grammar, morphology | Ambiguity, coverage |
| Word SMT, 1993 | Word | Noisy channel + EM | Parallel corpora | Learning from data | Multi-word units, order |
| Phrase SMT, 2003 | Phrase | Log-linear + n-gram LM | Parallel corpora | Local accuracy, fluency | Context, long reordering |
| NMT, 2014–15 | Sentence / subword | Encoder–decoder + attention | Parallel corpora | End-to-end, fluency, context | Compute, hallucination |
| Transformer, 2017 | Subword | Self-attention encoder–decoder | Parallel corpora | Parallel training, scale | Data, evaluation |
| Multilingual, 2017–22 | Subword + language tag | Shared model, MoE | Many corpora | Coverage, transfer | Capacity dilution |
| LLMs, 2023– | Prompt / document | General decoder-only | Pretraining + prompt | Context, instructions, breadth | Cost, reliability, metrics |

## 11. What is still open

- **Low-resource and unseen languages.** Data scarcity is still the main limit; mining, back-translation and transfer help but do not close the gap.
- **Document-level coherence.** Pronouns, gender, terminology and discourse span sentences; WMT has moved toward document-level evaluation but systems are still often evaluated per segment.
- **Hallucination and omission.** Neural systems, LLMs especially, can invent or drop content. Detecting it reliably is unsolved.
- **Evaluation.** Metrics correlate imperfectly with humans, and systems optimise the metrics they are measured on. COMET-style learned metrics improved correlation but are opaque and gameable; MQM is expensive.
- **Gender, politeness and cultural adaptation.** Ambiguous source text forces a choice, and models default to the majority.
- **Efficiency.** Serving translation at web scale with LLM quality and NMT latency is an open engineering trade-off.
- **Modality.** Speech, sign language, images and layout are increasingly part of the task.

## Sources

Primary papers and reports used above:

- Weaver (1949), translation memorandum; Brown et al. (1993), [The mathematics of statistical machine translation](https://aclanthology.org/J93-2003/).
- Koehn, Och and Marcu (2003), [Statistical phrase-based translation](https://aclanthology.org/N03-1017/); Koehn et al. (2007), [Moses](https://aclanthology.org/P07-2045/); Och and Ney (2003), [GIZA++](https://doi.org/10.1162/089120103321337421).
- Sutskever, Vinyals and Le (2014), [Sequence to sequence learning with neural networks](https://arxiv.org/abs/1409.3215); Bahdanau, Cho and Bengio (2015), [Neural MT by jointly learning to align and translate](https://arxiv.org/abs/1409.0473); Luong, Pham and Manning (2015), [Effective approaches to attention-based NMT](https://arxiv.org/abs/1508.04025); Cho et al. (2014), [Learning phrase representations](https://arxiv.org/abs/1406.1078).
- Sennrich, Haddow and Birch (2016), [Neural MT of rare words with subword units](https://arxiv.org/abs/1508.07909); Wu et al. (2016), [Google's neural MT system](https://arxiv.org/abs/1609.08144); Vaswani et al. (2017), [Attention is all you need](https://arxiv.org/abs/1706.03762).
- Johnson et al. (2017), [Google's multilingual NMT system](https://arxiv.org/abs/1611.04558); Liu et al. (2020), [mBART](https://arxiv.org/abs/2001.08210); Xue et al. (2021), [mT5](https://arxiv.org/abs/2010.11934); Fan et al. (2021), [M2M-100](https://arxiv.org/abs/2010.11125); Costa-jussà et al. (2022), [NLLB-200](https://arxiv.org/abs/2207.04672).
- Papineni et al. (2002), [BLEU](https://aclanthology.org/P02-1040/); Banerjee and Lavie (2005), [METEOR](https://aclanthology.org/W05-0909/); Popović (2015), [chrF](https://aclanthology.org/W15-3049/); Snover et al. (2006), TER; Post (2018), [sacreBLEU](https://arxiv.org/abs/1804.08771); Rei et al. (2020), [COMET](https://arxiv.org/abs/2009.09025).
- Koehn (2005), Europarl (MT Summit); Tiedemann (2012), OPUS (LREC); Sennrich, Haddow and Birch (2016), [back-translation](https://arxiv.org/abs/1511.06709).
- WMT25: [conference site](https://www.statmt.org/wmt25/) and Kocmi et al. (2025), [Findings of the WMT25 General MT Shared Task](https://www.statmt.org/wmt25/pdf/2025.wmt-1.22.pdf); [Preliminary ranking](https://arxiv.org/abs/2508.14909).
