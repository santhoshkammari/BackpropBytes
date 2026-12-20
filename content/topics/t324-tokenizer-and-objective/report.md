# 324 — Tokenizer and objective

**Part:** 09 Large Language Models
**Section:** Pretraining — Data, Objective & Scaling
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Before a single weight is trained, two choices decide what the model can learn: the **tokenizer**, which maps text to a sequence of integer IDs, and the **objective**, which says which of those IDs get a loss and what context is visible when predicting them. The tokenizer fixes the alphabet and the sequence length; the objective fixes the conditional distribution that the network is asked to model. The three canonical objectives are causal language modeling (predict the next token from the left), masked language modeling (predict hidden tokens from both sides), and span corruption / denoising (delete spans and reconstruct them in a decoder). Modern generative LLMs use causal LM, but tokenizers still range from 32K to 256K entries, and that choice changes compression, cost and multilingual fairness.

## Deep reads

### Source 1: Sennrich, Haddow & Birch (2016) — Neural Machine Translation of Rare Words with Subword Units (arXiv:1508.07909)

- BPE comes from data compression (Gage, 1994). The NLP version starts from characters and repeatedly merges the most frequent adjacent pair, so the vocabulary is whatever symbols exist after N merges.
- NMT vocabularies of the time held 30k–50k words; subword units give open-vocabulary translation with a fixed symbol set. Rare and unseen words decompose into pieces instead of becoming `UNK`.
- Merges are learned on the training text and applied to new text. The paper also proposes learning separate source/target vocabularies or sharing one, which is the joint-vocabulary choice every modern tokenizer makes.
- The algorithm is greedy: each merge is locally optimal for the current counts and never undone.

### Source 2: Radford et al. (2019) — GPT-2 (paper + openai/gpt-2 code)

- GPT-2 uses **byte-level BPE**: the base vocabulary is the 256 possible bytes instead of Unicode code points. The paper's reason: covering all Unicode symbols needs a base vocabulary of over 130,000 before any merges, against the 32,000–64,000 typical of BPE at the time.
- Byte-level BPE also means no `UNK`: any UTF-8 string is representable, at worst as individual bytes.
- A regex pre-tokenizer runs before BPE, so merges never cross word/number/punctuation boundaries. The released pattern is `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
- The code maps bytes to printable Unicode (`bytes_to_unicode`) because the BPE implementation operates on strings and would "barf" on whitespace and control characters.
- Final size: 256 byte symbols + 50,000 merges + one `<|endoftext|>` = **50,257**.

### Source 3: Kudo (2018) unigram LM and Kudo & Richardson (2018) SentencePiece (arXiv:1804.10959, arXiv:1808.06226)

- Unigram starts from a large candidate vocabulary, models each segmentation as a product of token probabilities, fits them with EM, then **prunes** tokens whose removal costs the least likelihood, until the target size is reached. Segmentation at inference is Viterbi over the lattice; sampling from the same lattice is subword regularization.
- BPE is a deterministic segmentation (apply merges in rank order); unigram is probabilistic, so the same word can be segmented differently on different epochs.
- SentencePiece trains directly on raw sentences, with no language-specific pre-tokenization. Whitespace is escaped as `▁` (U+2581) so it is an ordinary symbol, and decoding is just replacing it with a space.
- Its pipeline is normalizer (e.g. NFKC) → trainer (BPE or unigram) → encoder/decoder. Normalization is why `decode(encode(x))` is not always exactly `x`.

### Source 4: Devlin et al. (2019) — BERT (arXiv:1810.04805)

- Uses WordPiece (Wu et al., 2016); `bert-base-uncased` has **30,522** entries (HF config).
- MLM: mask **15%** of WordPiece tokens at random and predict the original ID from bidirectional context. Of the chosen positions, **80%** become `[MASK]`, **10%** a random token, **10%** stay unchanged.
- The 80/10/10 split exists because `[MASK]` never appears at fine-tuning time; showing real and random tokens keeps the model from trusting only the mask symbol.
- BERT also trained next-sentence prediction; RoBERTa (arXiv:1907.11692) later dropped NSP, used dynamic masking and much more data, and showed MLM alone is stronger.

### Source 5: Raffel et al. (2020) — T5 (arXiv:1910.10683)

- SentencePiece with a **32,000**-token vocabulary, shared by encoder and decoder.
- **Span corruption**: remove random spans covering **15%** of tokens (mean span length 3), replace each with a distinct sentinel (`<X>`, `<Y>`, …), and have the decoder output the removed spans in order, each preceded by its sentinel and ending with a final sentinel (`<Z>`).
- Loss is computed only on the decoder's span output, not on the corrupted input. Encoder is fully bidirectional; decoder is causal over the target spans.
- This is a denoising autoencoder objective: the model learns to reconstruct text from a corrupted version, which supports generation, unlike plain MLM.

### Source 6: The objective zoo and what changed around it

- **XLNet** (arXiv:1906.08237): permutation LM. Pick a factorization order at random, predict tokens in that order with bidirectional context, no `[MASK]` mismatch. It is still an autoregressive likelihood, just over many orders.
- **BART** (arXiv:1910.13461): denoising encoder-decoder with several noising schemes (token masking, token deletion, span infilling, sentence permutation, document rotation). Text infilling was the best.
- **ELECTRA** (arXiv:2003.10555): replaced token detection. A small generator corrupts tokens; a discriminator labels every token real or fake. The point: MLM learns from only ~15% of tokens per example, replaced-token detection learns from all of them, so it is more sample-efficient.
- **UL2** (arXiv:2205.05131): a mixture of denoisers: R (prefix LM / regular), S (span corruption), X (extreme spans up to long ranges), with mode-switching tokens at inference. The objective becomes a training mixture, not a single choice.
- **FIM** (arXiv:2207.14255): transform ~50% of documents into prefix–suffix–middle order (PSM) or suffix–prefix–middle (SPM) before training. The loss is unchanged CLM; the model learns infilling "for free" and loses a little ordinary left-to-right ability. Used for code completion.
- **Multi-token prediction** (arXiv:2404.19737): n independent heads predict tokens t+1 … t+n from the same trunk. Reports +12% HumanEval and +17% MBPP over next-token models, and up to 3× faster inference via self-speculative decoding.
- **Token-free models**: ByT5 (arXiv:2105.13626) runs on raw bytes, MegaByte (arXiv:2305.07185) runs on byte patches at multiple scales, BLT (arXiv:2412.09871) segments bytes into patches by next-byte entropy. The tokenizer becomes an architectural choice instead of a preprocessing step.
- **Vocabulary size**: "Scaling Laws with Vocabulary" (arXiv:2407.13623) finds the compute-optimal vocabulary grows with compute; it predicts Llama2-70B should have had at least **216K** tokens (7× its 32K). Empirically, 32K → 43K at 2.3e21 FLOPs raised ARC-Challenge from 29.1 to 32.0. Llama 3 (arXiv:2407.21783) went to 128K (100K tiktoken + 28K non-English) and improved English compression from 3.17 to 3.94 characters per token versus Llama 2; Gemma (arXiv:2403.08295) uses 256K.
- **Compression is not the whole story**: "Tokenization Is More Than Compression" (arXiv:2402.18376) builds PathPiece, which minimizes token count within pre-tokenization boundaries, and finds fewer tokens do not automatically mean better downstream scores; pre-tokenization rules matter a lot.
- **Fairness**: "Language Model Tokenizers Introduce Unfairness Between Languages" (arXiv:2305.15425) measures tokenizers producing up to ~15× more tokens for some languages, which multiplies cost and hurts quality.

## Building a vocabulary from scratch

A tokenizer is trained on a sample of the pretraining corpus, then frozen for the model's life. Four decisions are made at that moment:

1. **Pre-tokenization.** A regex or rule cuts text into chunks. Merges never cross a chunk boundary, so this is a real modeling choice: GPT-2's pattern keeps leading spaces with words; cl100k splits digits into groups of 1–3 (`\p{N}{1,3}`), so numbers cannot merge into one huge rare token; Llama splits every digit individually.
2. **Base alphabet.** Characters (the full Unicode space, 130k+ possible), bytes (exactly 256, always reversible), or a mix (SentencePiece byte fallback `<0xNN>`). Bytes are the standard for decoder-only models.
3. **Merge algorithm.** BPE (greedy most-frequent pair), unigram (probabilistic, then prune), or WordPiece (greedy merge that maximizes training-data likelihood).
4. **Target size V.** 32K (T5, Llama 2 era), 50K (GPT-2), 128K (Llama 3), 256K (Gemma, PaLM). This is a hyperparameter, not a law.

BPE, precisely: represent every chunk as a sequence of symbols; count adjacent pairs over the corpus; merge the most frequent pair into a new symbol and record the rule with its rank; repeat until the vocabulary reaches V. Encoding is not "re-count on the new text": it applies the learned merges in rank order (a heap over merge ranks does this in near-linear time). Training naively is O(V × corpus); production implementations (HF `tokenizers`, SentencePiece, tiktoken) are C++/Rust for this reason.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A small pre-tokenized corpus with word counts on the left. Counting adjacent pairs and merging the most frequent one produces new symbols in order: es, est, lo, low. The final vocabulary is the base symbols plus every merged symbol.">
<defs><marker id="r324a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">BPE: count pairs, merge the winner, repeat</text>
<text class="s ac" x="20" y="48">corpus (pre-tokenized)</text>
<text class="mono" x="20" y="72">low</text><text class="s m" x="118" y="72" text-anchor="end">×5</text>
<text class="mono" x="20" y="96">lower</text><text class="s m" x="118" y="96" text-anchor="end">×2</text>
<text class="mono" x="20" y="120">newest</text><text class="s m" x="118" y="120" text-anchor="end">×6</text>
<text class="mono" x="20" y="144">widest</text><text class="s m" x="118" y="144" text-anchor="end">×3</text>
<path class="ln" d="M136,112 H196" marker-end="url(#r324a)"/>
<text class="s m" x="166" y="102" text-anchor="middle">count pairs</text>
<text class="s ac" x="210" y="48">merges, in order</text>
<text class="mono s" x="210" y="72">#1 (e,s) ×9 → es</text>
<text class="mono s" x="210" y="96">#2 (es,t) ×9 → est</text>
<text class="mono s" x="210" y="120">#3 (l,o) ×7 → lo</text>
<text class="mono s" x="210" y="144">#4 (lo,w) ×7 → low</text>
<rect class="bxa" x="20" y="178" width="440" height="34" rx="5"/>
<text class="s" x="240" y="200" text-anchor="middle">vocabulary = base symbols + one new symbol per merge</text>
<text class="s m" x="20" y="238">GPT-2: 256 byte symbols + 50,000 merges + 1 end-of-text = 50,257.</text>
<text class="s m" x="20" y="258">Encoding later = apply those merges in rank order.</text>
<text class="s m" x="20" y="278">Rare text still works: the worst case is one token per byte.</text>
</svg>
<figcaption>Each merge adds exactly one token to the vocabulary; a 50k vocabulary is 50k such merges learned from counts.</figcaption>
</figure>

What the vocabulary buys and costs:

- **Shorter sequences.** A larger vocabulary packs more characters per token, so attention cost per character and the number of training steps to cover a corpus both fall. This is why Llama 3's 128K tokenizer reads 3.94 chars/token on English versus Llama 2's 3.17.
- **Bigger embedding and softmax.** The embedding matrix is V × d, and the output projection is another V × d when untied. At 128K tokens and d = 4096 that is ~0.5B parameters per matrix, which is a real fraction of an 8B model.
- **Rare-token economics.** A token that appears once gets one gradient update; the tail of a huge vocabulary is badly trained. This is the pressure behind pruning (unigram) and behind the "optimal V grows with compute" result: bigger models can afford to train a bigger tail.
- **Language coverage.** A vocabulary fitted mostly on English spends many tokens per word on other languages. The fairness paper measures differences of up to ~15× in token count for the same content, and that directly multiplies training and inference cost.

## The pretraining objective: what does the model actually learn?

Write a document as `x = (x_1, …, x_T)`. The causal LM objective is

`L(θ) = −(1/T) Σ_t log p_θ(x_t | x_<t)`.

That is maximum likelihood on the corpus, which is the same as minimizing cross-entropy between the empirical distribution and the model, which is the same as compressing the corpus as well as possible (the loss in nats is the code length; arXiv:2309.10668 makes this explicit and turns a LM into a compressor with arithmetic coding). To predict the next token well, the network must implicitly represent whatever generated the text: grammar, facts, style, translation pairs, arithmetic, dialogue structure. GPT-2's title for this is *unsupervised multitask learners*; GPT-3 showed that enough scale turns the same objective into few-shot behavior.

Two properties make it powerful:

- It is a **proper joint distribution** over sequences, so one model can score, sample, and condition on any prefix. That flexibility is why decoder-only CLM won for general-purpose models.
- The loss is **dense**: every position is a training signal, unlike MLM's 15%.

The mechanics are the shift trick. A causal transformer at position t produces logits `z_t ∈ R^V` from `x_≤t`. The target for `z_t` is `x_{t+1}`. So one forward pass over T tokens gives T−1 prediction problems, and the loss is just cross-entropy after dropping the last logits and the first input:

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Input tokens The cat sat on mat in a row. The target row below is the same sequence shifted left by one: cat sat on mat, with the last column empty because the final position has no next token. Each input position predicts the token below it.">
<defs><marker id="r324b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r324bw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The shift trick: one pass, T−1 losses</text>
<text class="s m" x="20" y="56">input x</text>
<rect class="bx" x="20" y="64" width="64" height="32"/><text class="mono" x="52" y="85" text-anchor="middle">The</text>
<rect class="bx" x="90" y="64" width="64" height="32"/><text class="mono" x="122" y="85" text-anchor="middle">cat</text>
<rect class="bx" x="160" y="64" width="64" height="32"/><text class="mono" x="192" y="85" text-anchor="middle">sat</text>
<rect class="bx" x="230" y="64" width="64" height="32"/><text class="mono" x="262" y="85" text-anchor="middle">on</text>
<rect class="bx" x="300" y="64" width="64" height="32"/><text class="mono" x="332" y="85" text-anchor="middle">mat</text>
<text class="s m" x="20" y="132">target y</text>
<rect class="bxo" x="20" y="140" width="64" height="32"/><text class="mono" x="52" y="161" text-anchor="middle">cat</text>
<rect class="bxo" x="90" y="140" width="64" height="32"/><text class="mono" x="122" y="161" text-anchor="middle">sat</text>
<rect class="bxo" x="160" y="140" width="64" height="32"/><text class="mono" x="192" y="161" text-anchor="middle">on</text>
<rect class="bxo" x="230" y="140" width="64" height="32"/><text class="mono" x="262" y="161" text-anchor="middle">mat</text>
<rect class="bxw" x="300" y="140" width="64" height="32" stroke-dasharray="4 3"/><text class="m" x="332" y="161" text-anchor="middle">∅</text>
<path class="ln" d="M52,96 V140" marker-end="url(#r324b)"/>
<path class="ln" d="M122,96 V140" marker-end="url(#r324b)"/>
<path class="ln" d="M192,96 V140" marker-end="url(#r324b)"/>
<path class="ln" d="M262,96 V140" marker-end="url(#r324b)"/>
<path class="ln dash" d="M332,96 V140" marker-end="url(#r324bw)"/>
<text class="mono s" x="20" y="204">logits: [T, V] → drop last row → [T−1, V]</text>
<text class="mono s" x="20" y="226">loss = cross_entropy(logits[:, :-1], x[1:])</text>
</svg>
<figcaption>Each position scores the token one step to its right; the final position has no target and is dropped in training.</figcaption>
</figure>

Details that matter in practice:

- **Causal mask.** Position t attends only to positions ≤ t. Without it the model could copy the target from the future and the loss would collapse.
- **Teacher forcing.** Training always conditions on true prefixes; generation conditions on the model's own outputs. That mismatch is exposure bias, and it is why sampling quality is not exactly the training loss.
- **Packing.** Documents are concatenated into fixed-length sequences, usually with an end-of-text token between them. Whether attention resets at document boundaries is a real choice; without resets, tokens can attend across documents.
- **Averaging.** `F.cross_entropy` averages over all target tokens. Padding is excluded with `ignore_index=-100`. The number is per token, so it is only comparable across models that share a tokenizer.
- **Perplexity.** `exp(mean loss)` is the effective number of equally likely choices per token. It looks better with a bigger vocabulary for free, because each token carries more text.
- **Bits per byte (BPB).** The tokenizer-independent number used by the Pile (arXiv:2101.00027): `BPB = (L_T / L_B) · log2(e^ℓ) = (L_T / L_B) · ℓ / ln(2)`, where `ℓ` is the mean loss in nats, `L_T` tokens and `L_B` bytes. It converts "loss per token" into "loss per byte of text", so a 32K and a 128K tokenizer can be compared.

What the model actually learns is therefore not "the next word" but a compressed predictive model of the corpus. The objective only decides where that model is asked to be accurate: every position (CLM), the hidden ones (MLM), or the removed spans (span corruption).

## Three flavors of prediction

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Three objectives on the same sentence. Causal LM supervises every next token with left context only. Masked LM hides two tokens and predicts them from both sides. Span corruption removes spans marked by sentinels and reconstructs them in a decoder.">
<text class="h" x="20" y="22">Causal LM (GPT, Llama)</text>
<rect class="bxa" x="20" y="34" width="56" height="30"/><text class="mono s" x="48" y="54" text-anchor="middle">The</text>
<rect class="bxa" x="82" y="34" width="56" height="30"/><text class="mono s" x="110" y="54" text-anchor="middle">cat</text>
<rect class="bxa" x="144" y="34" width="56" height="30"/><text class="mono s" x="172" y="54" text-anchor="middle">sat</text>
<rect class="bxa" x="206" y="34" width="56" height="30"/><text class="mono s" x="234" y="54" text-anchor="middle">on</text>
<rect class="bxa" x="268" y="34" width="56" height="30"/><text class="mono s" x="296" y="54" text-anchor="middle">mat</text>
<text class="s m" x="20" y="82">left context only; loss at every position</text>
<text class="h" x="20" y="116">Masked LM (BERT)</text>
<rect class="bx" x="20" y="128" width="56" height="30"/><text class="mono s" x="48" y="148" text-anchor="middle">The</text>
<rect class="bxa" x="82" y="128" width="56" height="30"/><text class="s" x="110" y="148" text-anchor="middle">[M]</text>
<rect class="bx" x="144" y="128" width="56" height="30"/><text class="mono s" x="172" y="148" text-anchor="middle">sat</text>
<rect class="bxa" x="206" y="128" width="56" height="30"/><text class="s" x="234" y="148" text-anchor="middle">[M]</text>
<rect class="bx" x="268" y="128" width="56" height="30"/><text class="mono s" x="296" y="148" text-anchor="middle">mat</text>
<text class="s m" x="20" y="176">both directions; loss only on the 15% masked</text>
<text class="h" x="20" y="210">Span corruption (T5)</text>
<rect class="bx" x="20" y="222" width="64" height="30"/><text class="mono s" x="52" y="242" text-anchor="middle">The</text>
<rect class="bxa" x="90" y="222" width="64" height="30"/><text class="mono s" x="122" y="242" text-anchor="middle">&lt;X&gt;</text>
<rect class="bx" x="160" y="222" width="64" height="30"/><text class="mono s" x="192" y="242" text-anchor="middle">on</text>
<rect class="bxa" x="230" y="222" width="64" height="30"/><text class="mono s" x="262" y="242" text-anchor="middle">&lt;Y&gt;</text>
<text class="s m" x="20" y="272">decoder reconstructs the spans:</text>
<rect class="bxa" x="20" y="280" width="64" height="30"/><text class="mono s" x="52" y="300" text-anchor="middle">&lt;X&gt;</text>
<rect class="bxo" x="90" y="280" width="64" height="30"/><text class="mono s" x="122" y="300" text-anchor="middle">sat</text>
<rect class="bxa" x="160" y="280" width="64" height="30"/><text class="mono s" x="192" y="300" text-anchor="middle">&lt;Y&gt;</text>
<rect class="bxo" x="230" y="280" width="64" height="30"/><text class="mono s" x="262" y="300" text-anchor="middle">mat</text>
<text class="s m" x="20" y="336">encoder sees corrupted text; loss only on sat and mat</text>
</svg>
<figcaption>Same sentence, three label sets: every next token, only the masked tokens, or only the removed spans.</figcaption>
</figure>

| | Causal LM | Masked LM | Span corruption |
|---|---|---|---|
| Context | left only | both sides | encoder both sides; decoder left |
| Loss on | every token | masked ~15% | removed spans |
| Can generate? | yes, token by token | only by iterative filling | yes, span by span |
| Joint distribution? | yes | no (masked positions are conditionally independent) | over the target spans |
| Typical models | GPT, Llama, Qwen | BERT, RoBERTa, ELECTRA-style encoders | T5, BART, UL2 |

- **Causal LM** trains the full joint `p(x)` and is the only flavor whose training loss is exactly the generation distribution. It wastes nothing: all T positions are supervised (the first is usually dropped or fed a BOS).
- **Masked LM** is a pseudo-likelihood: each masked position is predicted independently given the unmasked context, not as a joint over all masked positions. It produces strong bidirectional representations with little data augmentation, but it supervises only the corrupted subset and has no natural sampler. Its `[MASK]` token never appears downstream, hence the 80/10/10 trick.
- **Span corruption** is a conditional objective: encode the corrupted source, decode the missing spans. It gets bidirectional encoding and autoregressive decoding in one model, at the cost of an encoder-decoder architecture and a loss that only covers the spans. The sentinels are how the decoder knows which span it is currently writing.
- Variants blur the lines: XLNet is autoregressive over permutation orders; ELECTRA turns prediction into binary detection over every token; UL2 mixes R/S/X; GLM (arXiv:2103.10360) does autoregressive blank infilling; FIM keeps the CLM loss but rewrites the document order.

## The single fact

The model never sees text: it sees token IDs, and the objective is just a mask deciding which of those IDs get a cross-entropy term. The tokenizer defines the units and the objective defines the mask, so both must be fixed before pretraining and both change what "the loss went down" means.

## Source list

- Sennrich, Haddow, Birch, *Neural Machine Translation of Rare Words with Subword Units*, arXiv:1508.07909
- Kudo, *Subword Regularization*, arXiv:1804.10959
- Kudo, Richardson, *SentencePiece*, arXiv:1808.06226
- Wu et al., *Google's Neural Machine Translation System* (WordPiece), arXiv:1609.08144
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019; code: github.com/openai/gpt-2; tiktoken: github.com/openai/tiktoken
- Devlin et al., *BERT*, arXiv:1810.04805
- Liu et al., *RoBERTa*, arXiv:1907.11692
- Raffel et al., *T5*, arXiv:1910.10683
- Brown et al., *GPT-3*, arXiv:2005.14165
- Yang et al., *XLNet*, arXiv:1906.08237
- Lewis et al., *BART*, arXiv:1910.13461
- Clark et al., *ELECTRA*, arXiv:2003.10555
- Tay et al., *UL2*, arXiv:2205.05131
- Bavarian et al., *Efficient Training of Language Models to Fill in the Middle*, arXiv:2207.14255
- Gloeckle et al., *Better & Faster Large Language Models via Multi-token Prediction*, arXiv:2404.19737
- Xue et al., *ByT5*, arXiv:2105.13626
- Yu et al., *MEGABYTE*, arXiv:2305.07185
- Pagnoni et al., *Byte Latent Transformer*, arXiv:2412.09871
- Delétang et al., *Language Modeling Is Compression*, arXiv:2309.10668
- Schmidt et al., *Tokenization Is More Than Compression*, arXiv:2402.18376
- Tao et al., *Scaling Laws with Vocabulary*, arXiv:2407.13623
- Grattafiori et al., *The Llama 3 Herd of Models*, arXiv:2407.21783
- Gemma Team, *Gemma*, arXiv:2403.08295
- Touvron et al., *LLaMA*, arXiv:2302.13971
- Gao et al., *The Pile*, arXiv:2101.00027
- Provilkov et al., *BPE-Dropout*, arXiv:1910.13267
- Joshi et al., *SpanBERT*, arXiv:1907.10529
- Dong et al., *UniLM*, arXiv:1905.03197
- Du et al., *GLM*, arXiv:2103.10360
- Chowdhery et al., *PaLM*, arXiv:2204.02311
- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages*, arXiv:2305.15425
- Hugging Face docs, *Tokenization algorithms*; SentencePiece README; Karpathy, *minbpe*
