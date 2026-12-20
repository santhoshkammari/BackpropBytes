# 238 — Encoder-decoder family: T5 → mT5 / FLAN-T5 → UL2 → T5Gemma

**Part:** 06 Sequence Models & Transformers
**Section:** Pretraining Paradigms: Encoder, Decoder, Encoder-Decoder
**Status:** done
**Started:** 2026-12-21
**Method:** Read the primary papers (T5, mT5, FLAN, FLAN-T5, UL2, T5Gemma, T5Gemma 2, RedLLM) and the Hugging Face model docs, cross-check numbers in at least two places, then write.

## What we are looking at

T5 is the encoder-decoder answer to the pretraining question. Keep the whole Transformer from the 2017 translation paper: a bidirectional encoder, a causal decoder, and cross-attention between them. Then turn every NLP problem into the same shape, text in and text out, so one model, one loss and one decoding procedure cover translation, summarization, classification and question answering.

The pretraining objective is **span corruption**: drop 15% of the input tokens, replace each consecutive dropped span with a sentinel token, and ask the decoder to reconstruct the dropped spans. It is BERT's masked language modeling generalized from single tokens to variable-length spans, with the encoder reading the corrupted input and the decoder writing the missing pieces.

That recipe is the trunk of a family. mT5 keeps the architecture and objective but trains on 101 languages. FLAN-T5 keeps the weights and adds instruction tuning. UL2 keeps the architecture but replaces the single objective with a mixture of denoising modes. T5Gemma keeps the architecture but stops training from scratch: it adapts pretrained decoder-only Gemma weights into an encoder-decoder and continues with UL2. The architecture is the constant; the data, objective and initialization are what change.

## 1. The text-to-text framework

T5's move is to give every task the same interface: a string goes in, a string comes out. The task is named in a prefix inside the input, not in a head or a loss.

- Translation: `translate English to German: That is good.` → `Das ist gut.`
- Classification: `cola sentence: The course is jumping well.` → `not acceptable`
- NLI: a premise and hypothesis → `entailment`, `neutral` or `contradiction`
- Summarization: `summarize: ...` → the summary

The T5 paper states the reason plainly: this "allows the use of exactly the same training objective (teacher-forced maximum-likelihood) for every task, which in practice means that a single set of hyperparameters can be used for effective fine-tuning on any downstream task." It also means datasets can be mixed freely, and every task is evaluated the same way, by comparing generated text.

The cost is real. A class index is one token; a verbalized label is several. Structured outputs (boxes, spans, tables) have to be serialized. And the decoder pays for generating text even on tasks that are really classification. T5 accepts those costs to get uniformity. Later decoder-only chat models kept the spirit (everything is generation) while dropping the explicit input/output split.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three tasks in the same text-to-text form: a translation, a summarization and a classification. Each is input text with a task prefix on the left, an arrow, and the target text on the right. The bottom band says the weights, loss and decoder are the same for all three.">
<defs><marker id="tt1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One model, one format</text>
<text class="s m" x="170" y="42" text-anchor="middle">input text + task prefix</text>
<text class="s m" x="400" y="42" text-anchor="middle">target text</text>
<rect class="bx" x="20" y="50" width="300" height="32"/>
<text class="s mono" x="170" y="70" text-anchor="middle">translate to German: That is good.</text>
<path class="ln" d="M320,66 H340" marker-end="url(#tt1)"/>
<rect class="bx" x="345" y="50" width="115" height="32"/>
<text class="s mono" x="402" y="70" text-anchor="middle">Das ist gut.</text>
<rect class="bx" x="20" y="92" width="300" height="32"/>
<text class="s mono" x="170" y="112" text-anchor="middle">summarize: article text</text>
<path class="ln" d="M320,108 H340" marker-end="url(#tt1)"/>
<rect class="bx" x="345" y="92" width="115" height="32"/>
<text class="s mono" x="402" y="112" text-anchor="middle">short summary</text>
<rect class="bx" x="20" y="134" width="300" height="32"/>
<text class="s mono" x="170" y="154" text-anchor="middle">cola: The course is jumping well.</text>
<path class="ln" d="M320,150 H340" marker-end="url(#tt1)"/>
<rect class="bx" x="345" y="134" width="115" height="32"/>
<text class="s mono" x="402" y="154" text-anchor="middle">not acceptable</text>
<rect class="bxo" x="20" y="190" width="440" height="44"/>
<text class="s" x="240" y="210" text-anchor="middle">same weights, same loss, same decoder</text>
<text class="s m" x="240" y="226" text-anchor="middle">every task is just text in, text out</text>
</svg>
<figcaption>Classification is not special: the label is written as text, so the same model and loss handle every task.</figcaption>
</figure>

## 2. Why encoder-decoder fits sequence-to-sequence

Three attention patterns, one per paradigm:

- **Encoder-only** (BERT): bidirectional self-attention. Every token sees every token. Great representation for understanding, no native generation.
- **Decoder-only** (GPT): causal self-attention. Token t sees only t and earlier. Native generation, but the input is processed again at every step through the same causal mask.
- **Encoder-decoder** (T5, BART, UL2): a bidirectional encoder reads the input once, then a causal decoder generates the output while cross-attending to the encoder states.

The encoder-decoder split matches a task where the input and the output are different sequences. The encoder can see the whole input in both directions (no reason to hide the future of the input), and the decoder is causal only where it must be, over its own output. Cross-attention keys and values are computed once from the encoder output and reused for every generated token, which is also the efficient way to do it.

T5 ran the controlled comparison. In Table 2 of the paper, at the same training compute M:

| Architecture | Objective | Params | GLUE |
|---|---|---|---|
| Encoder-decoder | denoising | 2P | **83.28** |
| Encoder-decoder, shared params | denoising | P | 82.81 |
| Encoder-decoder, 6 layers | denoising | P | 80.88 |
| Prefix LM (decoder-only, bidirectional prefix) | denoising | P | 81.82 |
| Language model (decoder-only) | denoising | P | 74.70 |

The paper's conclusion: "For all tasks, the encoder-decoder architecture with the denoising objective performed best." Note the honest caveat in the table: the encoder-decoder has 2P parameters at the same compute, because both stacks are full-size. Sharing parameters between the stacks cost less than a point of GLUE, and halving the layers cost more. Prefix LM beats plain decoder-only, which the authors read as evidence that explicit encoder-decoder attention helps.

Decoder-only later won on generality and scale (GPT-3, PaLM). The encoder-decoder case did not disappear, though. The 2025 RedLLM study compares the two from 150M to 8B on RedPajama V1 (1.6T tokens) and FLAN instruction tuning, and summarizes: decoder-only is overall more compute-optimal during pretraining, while encoder-decoder shows comparable scaling and context-length extrapolation, and after instruction tuning is comparable or better on several tasks with substantially better inference efficiency. T5Gemma makes a similar claim for adapted models: balanced encoder-decoder models have similar inference FLOPs to their decoder-only counterparts, and a 9B encoder with a 2B decoder matches 2B generation latency while being much stronger.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="An encoder-decoder transformer. Input tokens go into a bidirectional encoder with no causal mask. Target tokens so far go into a causal decoder that also cross-attends to all encoder states. The decoder outputs the next token. Notes: the encoder sees every position; the decoder sees only past positions plus all encoder states.">
<defs><marker id="eda1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="eda2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Encoder-decoder Transformer</text>
<rect class="bx" x="30" y="38" width="44" height="26"/>
<text class="s mono" x="52" y="56" text-anchor="middle">The</text>
<rect class="bx" x="76" y="38" width="44" height="26"/>
<text class="s mono" x="98" y="56" text-anchor="middle">cat</text>
<rect class="bx" x="122" y="38" width="44" height="26"/>
<text class="s mono" x="144" y="56" text-anchor="middle">sat</text>
<rect class="bx" x="168" y="38" width="44" height="26"/>
<text class="s mono" x="190" y="56" text-anchor="middle">.</text>
<text class="s m" x="30" y="82">input tokens</text>
<rect class="bx" x="270" y="38" width="44" height="26"/>
<text class="s mono" x="292" y="56" text-anchor="middle">Das</text>
<rect class="bx" x="316" y="38" width="44" height="26"/>
<text class="s mono" x="338" y="56" text-anchor="middle">ist</text>
<rect class="bx" x="362" y="38" width="44" height="26"/>
<text class="s mono" x="384" y="56" text-anchor="middle">gut</text>
<text class="s m" x="270" y="82">target so far</text>
<path class="ln" d="M130,64 V95" marker-end="url(#eda1)"/>
<path class="ln" d="M350,64 V95" marker-end="url(#eda1)"/>
<rect class="bxa" x="30" y="95" width="190" height="95" rx="6"/>
<text class="h" x="125" y="118" text-anchor="middle">Encoder × N</text>
<text class="s" x="125" y="140" text-anchor="middle">bidirectional</text>
<text class="s" x="125" y="157" text-anchor="middle">self-attention</text>
<text class="s m" x="125" y="176" text-anchor="middle">no causal mask</text>
<rect class="bxo" x="260" y="95" width="190" height="95" rx="6"/>
<text class="h" x="355" y="118" text-anchor="middle">Decoder × N</text>
<text class="s" x="355" y="140" text-anchor="middle">causal self-attention</text>
<text class="s" x="355" y="157" text-anchor="middle">+ cross-attention</text>
<text class="s m" x="355" y="176" text-anchor="middle">reads all encoder states</text>
<path class="la" d="M220,142 H260" marker-end="url(#eda2)"/>
<text class="s m" x="240" y="134" text-anchor="middle">K,V</text>
<path class="ln" d="M355,190 V215" marker-end="url(#eda1)"/>
<rect class="bxo" x="300" y="215" width="110" height="28"/>
<text class="s mono" x="355" y="234" text-anchor="middle">next token</text>
<text class="s m" x="20" y="272">encoder: every position sees every position</text>
<text class="s m" x="20" y="292">decoder: position t sees ≤ t, plus all encoder states</text>
</svg>
<figcaption>The encoder reads the whole input both ways; the decoder is causal over its own output but cross-attends to every encoder position.</figcaption>
</figure>

## 3. T5 architecture

T5 is a standard Transformer encoder-decoder with a few deliberate simplifications. From §2.1 of the paper:

- Encoder and decoder blocks have self-attention, the decoder adds encoder-decoder attention, then a feed-forward network.
- Feed-forward is `dense → ReLU → dense`; the original T5 is not a GLU model.
- **Simplified LayerNorm:** activations are rescaled only, with no additive bias, applied before each subcomponent (pre-norm) with a residual around it.
- **Relative position embeddings:** a learned scalar bias per head, added to attention logits. Parameters are shared across layers; each layer has a per-head embedding. T5 uses 32 embeddings with log-spaced ranges up to offset 128, and one shared embedding beyond that.
- The output softmax shares its weights with the input embedding matrix.
- Vocabulary: 32,000 SentencePiece wordpieces, trained on English C4 plus a little German, French and Romanian so translation works.

The paper's model sizes:

| Variant | Enc layers | Dec layers | d_model | d_ff | heads | d_kv | Params |
|---|---|---|---|---|---|---|---|
| Small | 6 | 6 | 512 | 2,048 | 8 | 64 | 60M |
| Base | 12 | 12 | 768 | 3,072 | 12 | 64 | 220M |
| Large | 24 | 24 | 1,024 | 4,096 | 16 | 64 | 770M |
| 3B | 24 | 24 | 1,024 | 16,384 | 32 | 128 | ~2.8B |
| 11B | 24 | 24 | 1,024 | 65,536 | 128 | 128 | ~11B |

T5-Base is about twice BERT-Base's parameter count because it has two stacks of the same size, not because the layers are wider. That 2× is the architecture's main cost.

Pretraining in the paper: 2^19 = 524,288 steps, batch of 128 sequences of length 512 (about 2^16 tokens per batch), which the authors count as 2^35 ≈ 34B tokens. AdaFactor, inverse-square-root learning rate, 10^4 warmup steps, dropout 0.1. Later T5.1.1 checkpoints dropped dropout and switched the feed-forward to gated GELU; the FLAN-T5 Hugging Face docs describe FLAN-T5 as including "the same improvements as T5 version 1.1".

## 4. Span corruption and sentinel tokens

The objective (§3.1.4) in four steps:

1. Randomly choose 15% of the input tokens.
2. Group consecutive chosen tokens into spans.
3. Replace each span in the input with a **sentinel** token: `<X>`, `<Y>`, `<Z>`, ...
4. The target is the spans themselves, each preceded by the sentinel that replaced it, and the whole target ends with a final sentinel.

The paper's example, which is also Figure 2 of the T5 paper:

- Input: `Thank you <X> me to your party <Y> week.`
- Target: `<X> for inviting <Y> last <Z>`

The sentinels are not fixed words. They are extra IDs added to the vocabulary and assigned in order within each example: `<X>` always means "the first dropped span of this example", `<Y>` the second, and so on. The final `<Z>` has no span after it; it tells the decoder that the target is finished. Because the target contains only the dropped spans, it is roughly 15% of the input length, which makes pretraining cheaper on the decoder side.

Why spans rather than independent masks? The paper says the choice of consecutive spans and predicting only dropped tokens was made "to reduce the computational cost of pre-training". It also gives the model a run of tokens to generate per sentinel instead of isolated blanks.

The ablations in §3.3 found the recipe forgiving. Corruption rates of 10%, 15% and 25% were close; 50% clearly hurt GLUE and SQuAD. Average span length 3 slightly but significantly beat i.i.d. masking on most non-translation tasks, and span corruption was faster because targets are shorter. This is the same "short target" property that UL2 later attacks with extreme denoising.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Span corruption on the sentence Thank you for inviting me to your party last week. Two spans, for inviting and last, are replaced in the input by sentinel tokens X and Y. The target is X for inviting Y last Z: the dropped spans, each after its sentinel, with a final Z. The target is much shorter than the input.">
<text class="h" x="20" y="22">Span corruption: 15% dropped, mean span 3</text>
<text class="s m" x="20" y="50">input</text>
<rect class="bx" x="20" y="58" width="56" height="30"/>
<text class="s mono" x="48" y="78" text-anchor="middle">Thank</text>
<rect class="bx" x="76" y="58" width="40" height="30"/>
<text class="s mono" x="96" y="78" text-anchor="middle">you</text>
<rect class="bxa" x="116" y="58" width="40" height="30"/>
<text class="s mono" x="136" y="78" text-anchor="middle">&lt;X&gt;</text>
<rect class="bx" x="156" y="58" width="34" height="30"/>
<text class="s mono" x="173" y="78" text-anchor="middle">me</text>
<rect class="bx" x="190" y="58" width="32" height="30"/>
<text class="s mono" x="206" y="78" text-anchor="middle">to</text>
<rect class="bx" x="222" y="58" width="44" height="30"/>
<text class="s mono" x="244" y="78" text-anchor="middle">your</text>
<rect class="bx" x="266" y="58" width="52" height="30"/>
<text class="s mono" x="292" y="78" text-anchor="middle">party</text>
<rect class="bxa" x="318" y="58" width="40" height="30"/>
<text class="s mono" x="338" y="78" text-anchor="middle">&lt;Y&gt;</text>
<rect class="bx" x="358" y="58" width="44" height="30"/>
<text class="s mono" x="380" y="78" text-anchor="middle">week</text>
<rect class="bx" x="402" y="58" width="22" height="30"/>
<text class="s mono" x="413" y="78" text-anchor="middle">.</text>
<text class="s m" x="20" y="120">target</text>
<rect class="bxa" x="20" y="128" width="44" height="30"/>
<text class="s mono" x="42" y="148" text-anchor="middle">&lt;X&gt;</text>
<rect class="bx" x="64" y="128" width="36" height="30"/>
<text class="s mono" x="82" y="148" text-anchor="middle">for</text>
<rect class="bx" x="100" y="128" width="64" height="30"/>
<text class="s mono" x="132" y="148" text-anchor="middle">inviting</text>
<rect class="bxa" x="164" y="128" width="44" height="30"/>
<text class="s mono" x="186" y="148" text-anchor="middle">&lt;Y&gt;</text>
<rect class="bx" x="208" y="128" width="38" height="30"/>
<text class="s mono" x="227" y="148" text-anchor="middle">last</text>
<rect class="bxa" x="246" y="128" width="44" height="30"/>
<text class="s mono" x="268" y="148" text-anchor="middle">&lt;Z&gt;</text>
<text class="s" x="20" y="190">the same sentinel marks the same span in input and target</text>
<text class="s" x="20" y="212">the final sentinel says: the target ends here</text>
<text class="s m" x="20" y="234">target ≈ 15% of the input → a cheap decoder side</text>
</svg>
<figcaption>Sentinels are per-example placeholders, not words: they delimit the spans the decoder must produce.</figcaption>
</figure>

## 5. mT5: the same recipe in 101 languages

mT5 (Xue et al., 2021) is T5 with multilingual data and a bigger vocabulary. It keeps the encoder-decoder, the span-corruption objective and the text-to-text format.

**Data: mC4.** Common Crawl, all 71 monthly scrapes, cld3 language ID. The C4 filter that dropped lines not ending in English punctuation is replaced by a line-length filter (at least three lines of 200+ characters); then dedup lines across documents, drop pages with bad words, drop pages whose language confidence is below 70%, and keep every language with at least 10,000 pages. That yields 107 cld3 tags, but six are script variants of the same spoken language (e.g. `ru` and `ru-Latn`), so it is 101 languages. Table 6 of the paper: **6.6B pages, 6.3T tokens**.

**Vocabulary.** 250,000 wordpieces, following XLM-R, instead of T5's 32,000. More languages need more pieces.

**Models.** Small ≈300M, Base 580M, Large 1.2B, XL 3.7B, XXL 13B. They are larger than the matching T5 sizes because of the embedding table, not the layers.

**Training.** 1M steps, batch 1024, sequence 1024, about 1T tokens. Language sampling uses p ∝ p^0.3 (α = 0.3) so English does not drown everything else. No dropout, following T5.1.1. Average span length 3 during pretraining, but 10 when fine-tuning as a seq2seq objective, because mT5 has fewer characters per token.

**Accidental translation.** A multilingual generative model sometimes (partly) translates its answer into the wrong language in zero-shot settings. mT5's fix is to mix unlabeled pretraining data into fine-tuning, which the paper reports dramatically reduces it.

## 6. FLAN-T5: the same weights, told what to do

Instruction tuning is a post-training idea, not an architecture. FLAN (Wei et al., 2022) fine-tunes a 137B model on more than 60 datasets each phrased by instruction templates, holding out whole task clusters to test zero-shot generalization. The finding: "finetuning language models on a collection of datasets described via instructions substantially improves zero-shot performance on unseen tasks."

FLAN-T5 (Chung et al., 2022) scales that recipe and applies it to T5. The finetuning mixture has **1,836 tasks from 473 datasets in 146 task categories**, combining Muffin, T0-SF, NIV2 and chain-of-thought data. They instruction-tune T5 sizes from **80M to 11B** and release them as Flan-T5-Small/Base/Large/XL/XXL.

Results worth remembering:

- Flan-PaLM 540B beat PaLM 540B by **+9.4%** on average across held-out benchmarks.
- **Flan-T5-XL is 3B parameters and scores 52.4% on MMLU, above GPT-3 175B's 43.9%.**
- Flan-T5 11B beats T5 11B by double digits on several benchmarks and beats PaLM 62B on some BIG-Bench tasks.
- Chain-of-thought finetuning data helps reasoning, especially at larger sizes.

For the family, FLAN-T5 is the proof that an encoder-decoder checkpoint is a strong base for instruction following. The architecture did not change; the data format and the post-training did.

## 7. UL2: stop choosing one objective

UL2 (Tay et al., 2023) is the point where the objective becomes the variable. The paper separates the architecture from the self-supervision scheme, and argues the encoder-decoder vs decoder-only choice is "more of an efficiency trade-off". Its architecture is a T5-style encoder-decoder with GLU layers and T5 relative position biases.

**Mixture-of-Denoisers (MoD).** Three modes:

- **R, regular denoising:** standard T5 span corruption, spans of 2 to 5 tokens, about 15% masked. Teaches knowledge and short generation.
- **S, sequential denoising:** prefix language modeling. Split the sequence; the prefix is context with bidirectional attention, the suffix is the target. Closest to causal LM.
- **X, extreme denoising:** aggressive corruption, about 50% of the input masked, long spans or high corruption rates. The model must recover a large part of the input from a small context. This interpolates between span corruption and language modeling.

The actual mixture is seven denoiser configurations, mixed uniformly:

| Mode | Configurations |
|---|---|
| R | (µ = 3, r = 0.15) ∪ (µ = 8, r = 0.15) |
| S | (µ = L/4, r = 0.25, 1 span) |
| X | (µ = 3, r = 0.5) ∪ (µ = 8, r = 0.5) ∪ (µ = 64, r = 0.15) ∪ (µ = 64, r = 0.5) |

µ is mean span length, r is corruption rate, L is sequence length. The paper says all tasks have approximately equal participation, and the ablations find that S-denoising is necessary but only a small share (≈20%) is best; 50% hurts.

**Mode switching.** A paradigm token is prepended during pretraining: `[R]`, `[S]` or `[X]`. At fine-tuning the same token tells the model which behavior to use. The released 20B checkpoint maps them to `[NLU]` (R), `[S2S]` (S) and `[NLG]` (X). The ablation is blunt: using the right vs wrong prompt can make a 48% gap on one-shot XSum.

**The 20B model.** 32 encoder + 32 decoder layers, d_model 4,096, d_ff 16,384, 16 heads of dimension 256, T5's 32k SentencePiece, 1T tokens of C4, 2M steps, batch 1024, sequence 512/512, 512 TPUv4 chips, about a month, no dropout.

**Results.** UL2 beats T5 and GPT-like baselines on all 9 ablative setups (the paper reports +43.6% over T5 and +76.1% over the LM on average). At 20B it reports SOTA on 50 supervised tasks, beats GPT-3 175B on zero-shot SuperGLUE, triples T5-XXL on one-shot summarization, and after FLAN tuning is competitive with Flan-PaLM 62B on MMLU and Big-Bench.

The conceptual contribution matters most for this family: span corruption and language modeling are two ends of one dial. Set the span to the whole sequence and X-denoising becomes a language model. That is why UL2 is the bridge between the T5 era and the decoder-heavy era, and why T5Gemma later uses UL2 as its continued-pretraining objective.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="UL2's three denoiser modes on a ten-token strip. R regular: short accent spans, 15% corrupted, like T5. S sequential: first half visible as prefix, second half accent target. X extreme: long accent spans covering about half the strip. A bottom band says the R, S or X token picks the mode and the mixture is seven configs with equal share.">
<text class="h" x="20" y="22">UL2: one model, three denoisers</text>
<text class="s m" x="120" y="40">accent = corrupted (goes to the target)</text>
<text class="h" x="30" y="62">R</text>
<text class="s m" x="30" y="80">regular</text>
<rect class="bx" x="120" y="48" width="32" height="26"/>
<rect class="bx" x="154" y="48" width="32" height="26"/>
<rect class="bxa" x="188" y="48" width="32" height="26"/>
<rect class="bxa" x="222" y="48" width="32" height="26"/>
<rect class="bx" x="256" y="48" width="32" height="26"/>
<rect class="bx" x="290" y="48" width="32" height="26"/>
<rect class="bx" x="324" y="48" width="32" height="26"/>
<rect class="bxa" x="358" y="48" width="32" height="26"/>
<rect class="bx" x="392" y="48" width="32" height="26"/>
<rect class="bx" x="426" y="48" width="32" height="26"/>
<text class="s m" x="120" y="96">short spans, 15% → T5 span corruption</text>
<text class="h" x="30" y="142">S</text>
<text class="s m" x="30" y="160">sequential</text>
<rect class="bx" x="120" y="128" width="32" height="26"/>
<rect class="bx" x="154" y="128" width="32" height="26"/>
<rect class="bx" x="188" y="128" width="32" height="26"/>
<rect class="bx" x="222" y="128" width="32" height="26"/>
<rect class="bx" x="256" y="128" width="32" height="26"/>
<rect class="bxa" x="290" y="128" width="32" height="26"/>
<rect class="bxa" x="324" y="128" width="32" height="26"/>
<rect class="bxa" x="358" y="128" width="32" height="26"/>
<rect class="bxa" x="392" y="128" width="32" height="26"/>
<rect class="bxa" x="426" y="128" width="32" height="26"/>
<text class="s m" x="120" y="176">prefix LM: the target comes after the prefix</text>
<text class="h" x="30" y="222">X</text>
<text class="s m" x="30" y="240">extreme</text>
<rect class="bx" x="120" y="208" width="32" height="26"/>
<rect class="bxa" x="154" y="208" width="32" height="26"/>
<rect class="bxa" x="188" y="208" width="32" height="26"/>
<rect class="bxa" x="222" y="208" width="32" height="26"/>
<rect class="bx" x="256" y="208" width="32" height="26"/>
<rect class="bx" x="290" y="208" width="32" height="26"/>
<rect class="bxa" x="324" y="208" width="32" height="26"/>
<rect class="bxa" x="358" y="208" width="32" height="26"/>
<rect class="bxa" x="392" y="208" width="32" height="26"/>
<rect class="bx" x="426" y="208" width="32" height="26"/>
<text class="s m" x="120" y="256">~50% masked, long spans → close to a language model</text>
<rect class="bxo" x="20" y="280" width="440" height="44"/>
<text class="s" x="240" y="298" text-anchor="middle">the [R] / [S] / [X] token picks the mode</text>
<text class="s m" x="240" y="314" text-anchor="middle">mixture: 7 denoiser configs, equal share</text>
</svg>
<figcaption>One model is trained on all three corruption styles, and a mode token says which one to use at inference.</figcaption>
</figure>

## 8. T5Gemma: reuse decoder-only weights

By 2025 the practical problem was that decoder-only models had most of the compute and most of the checkpoints. T5Gemma (Zhang et al., 2025) asks whether you can get an encoder-decoder without pretraining one from scratch: adapt a pretrained decoder-only model.

**The recipe**, from §3 of the paper:

1. The encoder is the decoder-only model with self-attention switched from causal to bidirectional. No new weights.
2. The decoder keeps the same FFN and self-attention as the decoder-only model, and gains cross-attention with the same number of heads and head dimension, attending to the full encoder output.
3. Initialize the encoder from the decoder-only checkpoint. Initialize the decoder's FFN and self-attention from the corresponding layers. In the balanced setup, initialize cross-attention from self-attention; otherwise initialize it from scratch and warm it up for K steps while freezing everything else, then tune all parameters.
4. Continue pretraining with one of two objectives: **PrefixLM with knowledge distillation** from the decoder-only model, or **UL2**.

The architecture follows T5's encoder-decoder shape but uses Gemma 2 pieces: GQA, RoPE, GeGLU, RMSNorm, interleaved local/global attention.

**Models.** Gemma 2 series: 2B-2B (4.0B total), 9B-9B (16.7B), and 9B-2B (10.4B). T5-compatible series: Small, Base, Large, XL and an ML (~2B) size.

**Training.** The 8T-token Gemma 2 pretraining data, preprocessed as 4096-4096 PrefixLM or 8192-8192 UL2; up to 2T tokens of adaptation.

**Findings.**

- Encoder-decoder adaptation gives comparable or better pretraining performance and substantially better finetuning performance than the decoder-only counterpart. Gemma 2B-2B beats Gemma 2B by about 7% after instruction tuning.
- A 9B encoder with a 2B decoder beats 2B-2B by more than 3 points and has generation latency close to 2B, because the decoder is the part that runs per output token.
- PrefixLM and UL2 have different strengths: UL2 gives stronger contextual representations and wins on SuperGLUE across most settings; PrefixLM, trained with distillation, is stronger on the generation-style PT/IT benchmarks in most cases.
- Balanced encoder-decoder models have similar inference FLOPs to the decoder-only model they came from, but better quality per FLOP. The 2B-2B adaptation also beats training the same size from scratch at the larger sizes.

T5Gemma 2 (Dec 2025) continues the line with Gemma 3 as the base. It is multimodal (SigLIP image encoder feeding the encoder), trains ~2T tokens up to 16K sequence length, and evaluates up to 128K. Two efficiency changes: tie all word embeddings across encoder and decoder, and merge decoder self- and cross-attention into one joint module. It comes in 270M-270M, 1B-1B and 4B-4B, and reports comparable or better pretraining and better post-training than the matching Gemma 3 models, with a particular long-context advantage.

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="T5Gemma adaptation. A pretrained Gemma 2 decoder-only stack on the left is copied into an encoder stack with bidirectional attention and a decoder stack with causal self-attention plus cross-attention. The encoder feeds the decoder's cross-attention. Four notes describe the steps; the result is 2B-2B, 9B-2B and 9B-9B from Gemma 2, and T5Gemma 2 does the same from Gemma 3.">
<defs><marker id="tg1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="tg2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">T5Gemma: decoder-only → encoder-decoder</text>
<text class="h" x="20" y="46">Gemma 2 decoder</text>
<text class="h" x="180" y="46">Encoder</text>
<text class="h" x="340" y="46">Decoder</text>
<rect class="bx" x="20" y="58" width="120" height="34"/>
<text class="s mono" x="80" y="79" text-anchor="middle">causal block</text>
<rect class="bx" x="20" y="100" width="120" height="34"/>
<text class="s mono" x="80" y="121" text-anchor="middle">causal block</text>
<rect class="bx" x="20" y="142" width="120" height="34"/>
<text class="s mono" x="80" y="163" text-anchor="middle">causal block</text>
<path class="ln" d="M140,75 H180" marker-end="url(#tg1)"/>
<text class="s m" x="160" y="68" text-anchor="middle">copy</text>
<rect class="bxa" x="180" y="58" width="120" height="34"/>
<text class="s mono" x="240" y="79" text-anchor="middle">bidirectional</text>
<rect class="bxa" x="180" y="100" width="120" height="34"/>
<text class="s mono" x="240" y="121" text-anchor="middle">bidirectional</text>
<rect class="bxa" x="180" y="142" width="120" height="34"/>
<text class="s mono" x="240" y="163" text-anchor="middle">bidirectional</text>
<path class="la" d="M300,120 H340" marker-end="url(#tg2)"/>
<text class="s m" x="320" y="112" text-anchor="middle">cross</text>
<rect class="bxo" x="340" y="58" width="120" height="34"/>
<text class="s mono" x="400" y="79" text-anchor="middle">causal + cross</text>
<rect class="bxo" x="340" y="100" width="120" height="34"/>
<text class="s mono" x="400" y="121" text-anchor="middle">causal + cross</text>
<rect class="bxo" x="340" y="142" width="120" height="34"/>
<text class="s mono" x="400" y="163" text-anchor="middle">causal + cross</text>
<text class="s" x="20" y="205">1 · encoder: same weights, mask flipped to bidirectional</text>
<text class="s" x="20" y="227">2 · decoder: causal self-attention + new cross-attention</text>
<text class="s" x="20" y="249">3 · cross-attn starts from self-attn, or a short warmup</text>
<text class="s" x="20" y="271">4 · continue pretraining with UL2 or PrefixLM</text>
<rect class="bxo" x="20" y="292" width="440" height="44"/>
<text class="s" x="240" y="310" text-anchor="middle">Result: 2B-2B, 9B-2B, 9B-9B from Gemma 2</text>
<text class="s m" x="240" y="326" text-anchor="middle">T5Gemma 2 does the same from Gemma 3</text>
</svg>
<figcaption>The encoder is the old decoder with a different mask; the decoder keeps its causal half and learns cross-attention.</figcaption>
</figure>

## 9. The family in one table

| Model | Year | Base | Pretraining objective | Sizes | Data | What changed |
|---|---|---|---|---|---|---|
| T5 | 2019 | from scratch | span corruption (15%, span 3) | 60M–11B | C4, 750GB, 34B tokens trained | text-to-text + encoder-decoder |
| mT5 | 2020 | T5 | span corruption | 300M–13B | mC4, 6.3T tokens, 101 languages | multilingual data + 250k vocab |
| UL2 | 2022 | T5-like | mixture of R/S/X denoisers | 20B | C4, 1T tokens | objective is a mixture + mode token |
| FLAN-T5 | 2022 | T5.1.1 | span corruption, then instruction tuning | 80M–11B | 1,836 tasks | post-training, same architecture |
| T5Gemma | 2025 | Gemma 2 | PrefixLM or UL2 adaptation | 2B-2B–9B-9B, S–XL | Gemma 2 data, up to 2T tokens | decoder-only weights → encoder-decoder |
| T5Gemma 2 | 2025 | Gemma 3 | UL2 adaptation | 270M–4B | ~2T tokens, 16K train, 128K eval | multimodal, tied embeddings, merged attention |

## 10. Gotchas and open questions

- **Parameter counts are not comparable across paradigms.** An encoder-decoder has roughly twice the parameters of a decoder-only model with the same width and depth, but the per-token compute is similar because the decoder-only model runs its whole stack for every token. Compare at equal compute, not equal parameters.
- **Span corruption does not look like downstream targets.** Pretraining targets are short and sentinel-heavy; fine-tuning targets are full text. mT5's workaround (strip sentinels from targets at fine-tuning) hints at the mismatch, and UL2's X-denoising is the principled fix: train on large corruption so the decoder sometimes generates long targets.
- **Tokenizers are not interchangeable.** T5 is 32k, mT5 is 250k, T5Gemma is 256k. The same-looking checkpoint name does not mean the same embedding table.
- **T5's position signal is local.** The relative bias has 32 buckets up to offset 128 per layer; longer-range structure has to be built through depth. T5Gemma instead uses RoPE with interleaved local/global attention, which is a different long-context story.
- **Is the encoder-decoder comeback real?** T5Gemma argues yes on quality per inference FLOP, and RedLLM finds it competitive after instruction tuning. RedLLM also finds decoder-only more compute-optimal during pretraining. Both can be true: the pretraining curve favors decoder-only, the inference/deployment curve can favor encoder-decoder. This is an open trade-off, not a settled fact.

## Sources

- T5: Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*, JMLR 21 (2020), https://arxiv.org/abs/1910.10683 and https://jmlr.org/papers/v21/20-074.html
- T5 code: https://github.com/google-research/text-to-text-transfer-transformer
- Hugging Face T5 docs: https://huggingface.co/docs/transformers/model_doc/t5
- mT5: Xue et al., *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer*, https://arxiv.org/abs/2010.11934
- Hugging Face mT5 docs: https://huggingface.co/docs/transformers/model_doc/mt5
- FLAN: Wei et al., *Finetuned Language Models Are Zero-Shot Learners*, https://arxiv.org/abs/2109.01652
- FLAN-T5: Chung et al., *Scaling Instruction-Finetuned Language Models*, https://arxiv.org/abs/2210.11416
- Hugging Face FLAN-T5 docs: https://huggingface.co/docs/transformers/model_doc/flan-t5
- UL2: Tay et al., *UL2: Unifying Language Learning Paradigms*, https://arxiv.org/abs/2205.05131
- Hugging Face UL2 docs: https://huggingface.co/docs/transformers/model_doc/ul2
- T5Gemma: Zhang et al., *Encoder-Decoder Gemma: Improving the Quality-Efficiency Trade-Off via Adaptation*, https://arxiv.org/abs/2504.06225
- T5Gemma model card: https://huggingface.co/google/t5gemma-2b-2b-ul2
- Hugging Face T5Gemma docs: https://huggingface.co/docs/transformers/model_doc/t5gemma
- T5Gemma 2: Zhang et al., *T5Gemma 2: Seeing, Reading, and Understanding Longer*, https://arxiv.org/abs/2512.14856
- Hugging Face T5Gemma 2 docs: https://huggingface.co/docs/transformers/model_doc/t5gemma2
- RedLLM: Zhang et al., *Encoder-Decoder or Decoder-Only? Revisiting Encoder-Decoder Large Language Model*, https://arxiv.org/abs/2510.26622
- BART: Lewis et al., *BART: Denoising Sequence-to-Sequence Pre-training...*, https://arxiv.org/abs/1910.13461
- Transformer: Vaswani et al., *Attention Is All You Need*, https://arxiv.org/abs/1706.03762
- BERT: Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers...*, https://arxiv.org/abs/1810.04805
- PaLM: Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*, https://arxiv.org/abs/2204.02311
