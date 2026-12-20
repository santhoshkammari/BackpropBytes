# 239 — Choosing a paradigm

**Part:** 06 Sequence Models & Transformers
**Section:** Pretraining Paradigms: Encoder, Decoder, Encoder-Decoder
**Status:** done
**Started:** 2026-12-21
**Method:** read the primary papers (T5, BERT, GPT-3, UL2, T5Gemma, RedLLM, Ettin), pull the exact numbers, then write the notes.

## What the choice actually is

"Encoder, decoder or encoder-decoder" sounds like a choice of block. It is really three choices at once:

1. **Visibility** (the mask): can a token see the future?
2. **Objective** (the loss): which tokens are predicted, and from what corruption?
3. **Parameter split**: one stack, or two stacks, with shared or separate weights?

The same transformer block serves all three; only the mask, the loss and the wiring change. That is why UniLM could train unidirectional, bidirectional and sequence-to-sequence objectives in one shared stack just by switching masks, and why BART could describe itself as generalizing both BERT and GPT.

Most of the practical difference comes from the mask, because the mask decides what can be computed in parallel and what must wait.

## Three masks

<figure class="dg">
<svg viewBox="0 0 500 230" role="img" aria-label="Three six by six attention grids. Encoder-only attends everywhere. Decoder-only attends to the lower triangle. Encoder-decoder attends fully within the input, causally within the output, and from every output token to all input tokens.">
<text class="h" x="24" y="24">Encoder-only</text>
<text class="s m" x="24" y="42">BERT</text>
<text class="h" x="190" y="24">Decoder-only</text>
<text class="s m" x="190" y="42">GPT</text>
<text class="h" x="356" y="24">Encoder-decoder</text>
<text class="s m" x="356" y="42">T5</text>
<rect class="fa" x="24" y="56" width="16" height="16"/>
<rect class="fa" x="40" y="56" width="16" height="16"/>
<rect class="fa" x="56" y="56" width="16" height="16"/>
<rect class="fa" x="72" y="56" width="16" height="16"/>
<rect class="fa" x="88" y="56" width="16" height="16"/>
<rect class="fa" x="104" y="56" width="16" height="16"/>
<rect class="fa" x="24" y="72" width="16" height="16"/>
<rect class="fa" x="40" y="72" width="16" height="16"/>
<rect class="fa" x="56" y="72" width="16" height="16"/>
<rect class="fa" x="72" y="72" width="16" height="16"/>
<rect class="fa" x="88" y="72" width="16" height="16"/>
<rect class="fa" x="104" y="72" width="16" height="16"/>
<rect class="fa" x="24" y="88" width="16" height="16"/>
<rect class="fa" x="40" y="88" width="16" height="16"/>
<rect class="fa" x="56" y="88" width="16" height="16"/>
<rect class="fa" x="72" y="88" width="16" height="16"/>
<rect class="fa" x="88" y="88" width="16" height="16"/>
<rect class="fa" x="104" y="88" width="16" height="16"/>
<rect class="fa" x="24" y="104" width="16" height="16"/>
<rect class="fa" x="40" y="104" width="16" height="16"/>
<rect class="fa" x="56" y="104" width="16" height="16"/>
<rect class="fa" x="72" y="104" width="16" height="16"/>
<rect class="fa" x="88" y="104" width="16" height="16"/>
<rect class="fa" x="104" y="104" width="16" height="16"/>
<rect class="fa" x="24" y="120" width="16" height="16"/>
<rect class="fa" x="40" y="120" width="16" height="16"/>
<rect class="fa" x="56" y="120" width="16" height="16"/>
<rect class="fa" x="72" y="120" width="16" height="16"/>
<rect class="fa" x="88" y="120" width="16" height="16"/>
<rect class="fa" x="104" y="120" width="16" height="16"/>
<rect class="fa" x="24" y="136" width="16" height="16"/>
<rect class="fa" x="40" y="136" width="16" height="16"/>
<rect class="fa" x="56" y="136" width="16" height="16"/>
<rect class="fa" x="72" y="136" width="16" height="16"/>
<rect class="fa" x="88" y="136" width="16" height="16"/>
<rect class="fa" x="104" y="136" width="16" height="16"/>
<rect class="ln" x="24" y="56" width="96" height="96"/>
<rect class="fa" x="190" y="56" width="16" height="16"/>
<rect class="fm" x="206" y="56" width="16" height="16"/>
<rect class="fm" x="222" y="56" width="16" height="16"/>
<rect class="fm" x="238" y="56" width="16" height="16"/>
<rect class="fm" x="254" y="56" width="16" height="16"/>
<rect class="fm" x="270" y="56" width="16" height="16"/>
<rect class="fa" x="190" y="72" width="16" height="16"/>
<rect class="fa" x="206" y="72" width="16" height="16"/>
<rect class="fm" x="222" y="72" width="16" height="16"/>
<rect class="fm" x="238" y="72" width="16" height="16"/>
<rect class="fm" x="254" y="72" width="16" height="16"/>
<rect class="fm" x="270" y="72" width="16" height="16"/>
<rect class="fa" x="190" y="88" width="16" height="16"/>
<rect class="fa" x="206" y="88" width="16" height="16"/>
<rect class="fa" x="222" y="88" width="16" height="16"/>
<rect class="fm" x="238" y="88" width="16" height="16"/>
<rect class="fm" x="254" y="88" width="16" height="16"/>
<rect class="fm" x="270" y="88" width="16" height="16"/>
<rect class="fa" x="190" y="104" width="16" height="16"/>
<rect class="fa" x="206" y="104" width="16" height="16"/>
<rect class="fa" x="222" y="104" width="16" height="16"/>
<rect class="fa" x="238" y="104" width="16" height="16"/>
<rect class="fm" x="254" y="104" width="16" height="16"/>
<rect class="fm" x="270" y="104" width="16" height="16"/>
<rect class="fa" x="190" y="120" width="16" height="16"/>
<rect class="fa" x="206" y="120" width="16" height="16"/>
<rect class="fa" x="222" y="120" width="16" height="16"/>
<rect class="fa" x="238" y="120" width="16" height="16"/>
<rect class="fa" x="254" y="120" width="16" height="16"/>
<rect class="fm" x="270" y="120" width="16" height="16"/>
<rect class="fa" x="190" y="136" width="16" height="16"/>
<rect class="fa" x="206" y="136" width="16" height="16"/>
<rect class="fa" x="222" y="136" width="16" height="16"/>
<rect class="fa" x="238" y="136" width="16" height="16"/>
<rect class="fa" x="254" y="136" width="16" height="16"/>
<rect class="fa" x="270" y="136" width="16" height="16"/>
<rect class="ln" x="190" y="56" width="96" height="96"/>
<rect class="fa" x="356" y="56" width="16" height="16"/>
<rect class="fa" x="372" y="56" width="16" height="16"/>
<rect class="fa" x="388" y="56" width="16" height="16"/>
<rect class="fm" x="404" y="56" width="16" height="16"/>
<rect class="fm" x="420" y="56" width="16" height="16"/>
<rect class="fm" x="436" y="56" width="16" height="16"/>
<rect class="fa" x="356" y="72" width="16" height="16"/>
<rect class="fa" x="372" y="72" width="16" height="16"/>
<rect class="fa" x="388" y="72" width="16" height="16"/>
<rect class="fm" x="404" y="72" width="16" height="16"/>
<rect class="fm" x="420" y="72" width="16" height="16"/>
<rect class="fm" x="436" y="72" width="16" height="16"/>
<rect class="fa" x="356" y="88" width="16" height="16"/>
<rect class="fa" x="372" y="88" width="16" height="16"/>
<rect class="fa" x="388" y="88" width="16" height="16"/>
<rect class="fm" x="404" y="88" width="16" height="16"/>
<rect class="fm" x="420" y="88" width="16" height="16"/>
<rect class="fm" x="436" y="88" width="16" height="16"/>
<rect class="fo" x="356" y="104" width="16" height="16"/>
<rect class="fo" x="372" y="104" width="16" height="16"/>
<rect class="fo" x="388" y="104" width="16" height="16"/>
<rect class="fa" x="404" y="104" width="16" height="16"/>
<rect class="fm" x="420" y="104" width="16" height="16"/>
<rect class="fm" x="436" y="104" width="16" height="16"/>
<rect class="fo" x="356" y="120" width="16" height="16"/>
<rect class="fo" x="372" y="120" width="16" height="16"/>
<rect class="fo" x="388" y="120" width="16" height="16"/>
<rect class="fa" x="404" y="120" width="16" height="16"/>
<rect class="fa" x="420" y="120" width="16" height="16"/>
<rect class="fm" x="436" y="120" width="16" height="16"/>
<rect class="fo" x="356" y="136" width="16" height="16"/>
<rect class="fo" x="372" y="136" width="16" height="16"/>
<rect class="fo" x="388" y="136" width="16" height="16"/>
<rect class="fa" x="404" y="136" width="16" height="16"/>
<rect class="fa" x="420" y="136" width="16" height="16"/>
<rect class="fa" x="436" y="136" width="16" height="16"/>
<rect class="ln" x="356" y="56" width="96" height="96"/>
<text class="s m" x="24" y="172">sees everything</text>
<text class="s m" x="190" y="172">sees the past</text>
<text class="s m" x="356" y="172">input then output</text>
<rect class="fa" x="24" y="194" width="12" height="12"/><text class="s" x="42" y="204">self-attention</text>
<rect class="fo" x="150" y="194" width="12" height="12"/><text class="s" x="168" y="204">cross-attention</text>
<rect class="fm" x="290" y="194" width="12" height="12"/><text class="s" x="308" y="204">masked</text>
</svg>
<figcaption>Rows attend to columns. The mask is the only thing that differs between the three paradigms.</figcaption>
</figure>

Reading the grids: rows are the token doing the attending, columns are the tokens it can see. Accent is self-attention, green is cross-attention, grey is masked.

- **Encoder-only:** all S² pairs. No token waits for another, so the whole sequence is one parallel matmul, and every representation is contextual in both directions.
- **Decoder-only:** the lower triangle, T(T+1)/2 pairs. Token t sees 0..t. Training still scores every position (T predictions per sequence), and generation needs only the newest row because past keys and values are cached.
- **Encoder-decoder:** encoder S², decoder T², plus cross-attention T×S. The input is read once, in parallel, and the decoder writes output while looking at the whole encoded input.

The cost asymmetry matters. The encoder's S² is paid once per input; the decoder's T² is paid token by token, but each step is one row against a cache. For long inputs and short outputs (summarize 30 pages into 5 lines), encoder-decoder puts the expensive part where it runs in parallel.

## The parameter and compute split

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="At equal training compute M, an encoder-decoder with L plus L layers has 2P parameters while a decoder-only model with L layers has P. The encoder reads the input in parallel, so step time is nearly the same.">
<defs><marker id="r239d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Equal FLOPs M, different parameter split</text>
<text class="s" x="30" y="52">Encoder-decoder · 2P params</text>
<rect class="bxa" x="30" y="64" width="95" height="64" rx="6"/>
<text class="h" x="77" y="90" text-anchor="middle">encoder</text>
<text class="s m" x="77" y="110" text-anchor="middle">L layers</text>
<rect class="bxa" x="175" y="64" width="95" height="64" rx="6"/>
<text class="h" x="222" y="90" text-anchor="middle">decoder</text>
<text class="s m" x="222" y="110" text-anchor="middle">L layers</text>
<path class="ln" d="M125,96 H167" marker-end="url(#r239d2a)"/>
<text class="s m" x="146" y="86" text-anchor="middle">cross</text>
<text class="s m" x="146" y="120" text-anchor="middle">attn</text>
<text class="s" x="330" y="52">Decoder-only · P params</text>
<rect class="bx" x="330" y="64" width="95" height="64" rx="6"/>
<text class="h" x="377" y="90" text-anchor="middle">decoder</text>
<text class="s m" x="377" y="110" text-anchor="middle">L layers</text>
<text class="s" x="30" y="160">Encoder reads S tokens at once; decoder writes T tokens.</text>
<text class="s" x="30" y="180">Parameters double, but T5 measured nearly identical step times.</text>
<text class="s m" x="30" y="210">At inference: encoder once per input, decoder once per generated token.</text>
<text class="s m" x="30" y="230">Cross-attention is about 10% of the parameters.</text>
</svg>
<figcaption>Equal compute does not mean equal parameters: the encoder is a parallel second pathway.</figcaption>
</figure>

T5 makes the comparison precise (section 3.2.2). With P = parameters of a 12-layer base stack and M = FLOPs to process one input-target pair with an L+L encoder-decoder:

- encoder-decoder, L+L layers: 2P parameters, M FLOPs;
- shared encoder-decoder: P parameters, M FLOPs;
- encoder-decoder with L/2 + L/2 layers: P parameters, M/2 FLOPs;
- decoder-only, L layers: P parameters, M FLOPs;
- prefix LM: same as decoder-only, but the prefix is fully visible.

T5 observed nearly identical step times for L-layer language models and L+L-layer encoder-decoder models, and cross-attention parameters are about 10% of the total. So at equal training compute the encoder-decoder gets twice the parameters but not twice the time. That is the "model sparsity" argument UL2 repeats later: the encoder is a second, parallel pathway.

At inference the split changes again. The encoder processes the input once; the decoder is called once per generated token with a KV cache. Encoder-decoder pays S once plus T steps; decoder-only pays S+T steps over the prompt and then T. For short outputs the encoder cost can dominate; for long outputs the decoder does.

## What each paradigm is good at

### Encoder-only (BERT family)

BERT (2018): base 110M = 12 layers, 768 hidden, 12 heads; large 340M = 24 layers, 1024 hidden, 16 heads; max 512 tokens. Objective: mask 15% of tokens, replace 80% with [MASK], 10% random, 10% unchanged; predict the originals, plus next-sentence prediction. Results: GLUE 80.5, MNLI 86.7, SQuAD v1.1 93.2 F1, SQuAD v2.0 83.1 F1.

The family then fixed BERT's weak points:

- **RoBERTa:** drop NSP, dynamic masks, more data and bigger batches.
- **SpanBERT:** mask spans, not isolated tokens, and add a span-boundary objective; SQuAD v1.1 94.6 F1, v2.0 88.7 F1.
- **ALBERT:** sentence-order prediction instead of NSP; share weights across layers.
- **ELECTRA:** replaced-token detection, a discriminator that learns from every token instead of only the 15% masked ones.
- **DeBERTa:** disentangled content and position attention.
- **ModernBERT (2024):** 149M/395M, 2T tokens, 8192-token context, alternating global and local attention (global every 3 layers, local window 128), RoPE, GeGLU, unpadding.

The shape of the win: the output is a label or a vector, not text. Every token has seen the whole input, there is no causal bottleneck, and one forward pass gives all representations. That is why encoders still own classification, NER, and embedding/retrieval.

Retrieval deserves its own note because it is where "encoder" quietly runs the world:

- **Sentence-BERT:** a cross-encoder needs one forward pass per pair, n² for n candidates; a bi-encoder maps each text to a vector once, and cosine does the rest.
- **DPR:** dual-encoder dense retrieval beats BM25 by 9–19 points absolute top-20 accuracy.
- **E5, BGE, GTE:** bi-encoder embedding models trained with contrastive objectives.
- **Nogueira and Cho:** BERT as a cross-encoder reranker, +27% relative MRR@10 on MS MARCO.
- **RAG:** DPR retriever plus a seq2seq generator, marginalizing over the top-K documents.

The usual production pattern is both: a bi-encoder (fast, precompute all vectors, ANN index) to fetch top-k, then a cross-encoder (slow, accurate, sees query and document together) to rerank.

### Decoder-only (GPT family)

GPT-3 (175B), PaLM (540B), Llama. One objective: next token. Training scores every position, so the signal is dense; at inference everything is a loop over the cache.

Why it took over as the general model:

- One objective, no corruption pipeline, no task-specific head.
- Every task can be phrased as text continuation, so in-context learning comes for free.
- The causal mask is exactly what generation needs; there is no train/inference mismatch.
- It scales: the compute-optimal frontier favors it during pretraining (RedLLM, below).

What it gives up: bidirectional context on the input. For classification you pool or append a head; for retrieval you use an encoder-style adaptation or a separate encoder; for long inputs the prompt is read through the causal stream, though the KV cache makes that cheap after the first pass.

### Encoder-decoder (T5 family)

T5, BART, mT5, UL2, Whisper, PaLI, PEGASUS.

T5: span corruption, 15% of tokens, mean span 3, sentinel tokens, trained on C4, up to 11B parameters. BART: a denoising autoencoder over many noising functions, described as generalizing BERT's bidirectional encoder and GPT's left-to-right decoder. UniLM: one stack, three masks. PEGASUS: gap-sentence generation for summarization. mT5: 101 languages. Whisper: speech encoder plus text decoder, 680k hours, 117k multilingual, 125k translation, 96 languages, 39M–1550M parameters. PaLI: ViT image encoder plus text decoder.

The shape of the win: input and output are different objects. The encoder builds a full bidirectional representation once; the decoder generates the target while cross-attending to it. That fits translation, summarization, speech recognition, OCR, and any "read X, write Y" task. It is also the natural shape when the target is short and structured relative to the input.

## What the evidence says

The paradigms have been compared many times, and the ranking depends on what is measured and when.

### Equal compute on the same data: T5

<figure class="dg">
<svg viewBox="0 0 500 280" role="img" aria-label="T5 equal-compute bars. GLUE: encoder-decoder 83.3, prefix LM 81.8, decoder LM 74.7. SQuAD: 80.9, 78.9, 61.1. CNN-DM Rouge-2: 19.2, 18.6, 17.9.">
<rect class="fa" x="20" y="10" width="12" height="12"/><text class="s" x="38" y="21">Encoder-decoder (2P)</text>
<rect class="fm" x="210" y="10" width="12" height="12"/><text class="s" x="228" y="21">Prefix LM (P)</text>
<rect class="fw" x="350" y="10" width="12" height="12"/><text class="s" x="368" y="21">Decoder LM (P)</text>
<text class="h" x="20" y="82">GLUE</text>
<rect class="fa" x="100" y="58" width="233" height="14"/>
<text class="s mono" x="341" y="69">83.3</text>
<rect class="fm" x="100" y="78" width="229" height="14"/>
<text class="s mono" x="337" y="89">81.8</text>
<rect class="fw" x="100" y="98" width="209" height="14"/>
<text class="s mono" x="317" y="109">74.7</text>
<text class="h" x="20" y="152">SQuAD</text>
<rect class="fa" x="100" y="128" width="226" height="14"/>
<text class="s mono" x="334" y="139">80.9</text>
<rect class="fm" x="100" y="148" width="221" height="14"/>
<text class="s mono" x="329" y="159">78.9</text>
<rect class="fw" x="100" y="168" width="171" height="14"/>
<text class="s mono" x="279" y="179">61.1</text>
<text class="h" x="20" y="222">CNN-DM</text>
<rect class="fa" x="100" y="198" width="215" height="14"/>
<text class="s mono" x="323" y="209">19.2</text>
<rect class="fm" x="100" y="218" width="208" height="14"/>
<text class="s mono" x="316" y="229">18.6</text>
<rect class="fw" x="100" y="238" width="201" height="14"/>
<text class="s mono" x="309" y="249">17.9</text>
<text class="s m" x="20" y="270">GLUE and SQuAD: 0–100 · CNN-DM Rouge-2: 0–25</text>
</svg>
<figcaption>T5 Table 2: same training FLOPs M; encoder-decoder has 2P parameters, the other two have P.</figcaption>
</figure>

| model | params | GLUE | CNN-DM (R-2) | SQuAD |
|---|---|---|---|---|
| encoder-decoder, denoising | 2P | 83.28 | 19.24 | 80.88 |
| encoder-decoder, shared | P | 82.81 | 18.78 | 80.63 |
| encoder-decoder, 6+6 layers | P | 80.88 | 18.97 | 77.59 |
| decoder-only LM | P | 74.70 | 17.93 | 61.14 |
| prefix LM | P | 81.82 | 18.61 | 78.94 |

Two things stand out. Prefix LM (the same stack as the decoder, just bidirectional over the input) recovers most of the gap, and the plain LM decoder is far behind on SQuAD, where the answer must be read out of the input. Parameter sharing costs little (82.81 vs 83.28 on GLUE).

### The objective can matter more than the backbone: UL2

UL2 (20B) mixed three denoisers: R (regular span corruption, short spans, about 15%), S (sequential, i.e. prefix LM), X (extreme: spans of at least 12 tokens or at least 30% corruption), and switched modes at finetuning time. The paper's conclusion is blunt: the choice of denoiser has significantly more impact than the backbone. It argues encoder-decoder should be preferred "if and only if" parameter storage is not a concern; with a parameter constraint, a prefix-LM decoder is a suitable alternative. It also notes that at equal parameters and throughput, the encoder-decoder can be read as a form of model sparsity.

### Zero-shot vs after finetuning: BigScience

Six models over 5B parameters, 168B tokens each, same data, varying architecture and objective:

- right after unsupervised pretraining, a causal decoder with a full LM objective had the best zero-shot generalization;
- after multitask prompted finetuning, non-causal models trained with MLM did best;
- adapting a causal decoder to non-causal plus MLM converges 3.3× faster than training the other direction.

So "which paradigm" depends on whether you are shipping a zero-shot model or a finetuned one.

### The scaling frontier: RedLLM

RedLLM compares prefix-LM encoder-decoder against decoder-only from about 150M to 8B parameters, 1.6T RedPajama tokens, then FLAN instruction tuning.

- Decoder-only almost dominates the compute-optimal pretraining frontier.
- Encoder-decoder is weak at zero/few-shot during pretraining.
- After instruction tuning they are comparable, sometimes better for the encoder-decoder, with substantially better inference efficiency; the paper calls it the best quality-efficiency trade-off.

That last point is the modern case for encoder-decoder: not higher quality per training FLOP, but more quality per inference FLOP.

### Paired architectures, same recipe: Ettin

Ettin trains paired encoder-only and decoder-only models from 17M to 1B, up to 2T tokens, with the same data and recipe:

- encoders win classification (MNLI) and retrieval (MS MARCO);
- decoders win generation;
- a 400M encoder beats a 1B decoder on MNLI, and a 400M decoder beats a 1B encoder on generation;
- converting a trained model to the other paradigm by continued training is subpar: a 400M encoder still beats a 1B decoder continue-trained with MLM.

The architecture is not a small effect, and it is not fixable after the fact for free.

### Adaptation: T5Gemma and T5Gemma 2

T5Gemma starts from Gemma 2 decoder-only checkpoints, flips the encoder to bidirectional attention, and keeps pretraining as an encoder-decoder with PrefixLM or UL2 for up to 2T tokens. Sizes include 2B-2B, 9B-9B and 9B-2B.

- 2B-2B has inference FLOPs similar to Gemma 2 2B and dominates the quality-inference frontier across pretraining, instruction tuning and SuperGLUE.
- 9B-2B has latency close to Gemma 2 2B but clearly better accuracy.
- UL2 was stronger on SuperGLUE and representation quality; PrefixLM was stronger on generative scores when distillation was used.
- Adaptation beats training from scratch.

T5Gemma 2 (270M/1B/4B, about 2T UL2 tokens, up to 16K input and output) adds two efficiency tricks: tied embeddings save 10.5% of parameters, merging decoder self-attention and cross-attention saves 6.5%. It also reports the classic encoder-decoder strength on long context.

The lesson: the paradigm is not a property you must choose before pretraining. You can buy a decoder-only checkpoint and convert it.

### Where scale changes the answer: PaLM

PaLM (540B, decoder-only) notes that at equal training cost span-corruption encoder-decoder models generally beat decoder-only on classification finetuning (citing T5), but at 540B the decoder-only model is competitive with the best encoder-decoder on SuperGLUE. Scale can buy back what the mask gives away, at least on benchmarks.

## Hybrids

<figure class="dg">
<svg viewBox="0 0 500 240" role="img" aria-label="Adaptation pipeline: a pretrained decoder-only checkpoint is copied into a bidirectional encoder and a causal decoder, then pretraining continues with UL2 or PrefixLM to make an encoder-decoder.">
<defs><marker id="r239d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="50" y="16" width="400" height="34" rx="6"/>
<text x="250" y="38" text-anchor="middle">pretrained decoder-only checkpoint (Gemma 2)</text>
<path class="ln" d="M250,50 V66" marker-end="url(#r239d4a)"/>
<rect class="bx" x="50" y="66" width="400" height="34" rx="6"/>
<text x="250" y="88" text-anchor="middle">copy weights: encoder bidirectional, decoder causal</text>
<path class="ln" d="M250,100 V116" marker-end="url(#r239d4a)"/>
<rect class="bxo" x="50" y="116" width="400" height="34" rx="6"/>
<text x="250" y="138" text-anchor="middle">UL2 / PrefixLM pretraining → encoder-decoder</text>
<text class="s m" x="250" y="176" text-anchor="middle">Prefix-LM alternative: one stack, prefix bidirectional.</text>
<text class="s m" x="250" y="196" text-anchor="middle">Prepend alternative: encoder features as extra decoder tokens.</text>
<text class="s m" x="250" y="216" text-anchor="middle">Result: T5Gemma, 2B-2B to 9B-2B, from a decoder checkpoint.</text>
</svg>
<figcaption>The paradigms are a spectrum: you can move a checkpoint from one to another by changing masks and continuing pretraining.</figcaption>
</figure>

Most strong systems sit between the pure paradigms:

- **Prefix LM:** one stack, prefix bidirectional, rest causal (UniLM, T5's baseline, RedLLM's pretraining).
- **Prepend:** give the decoder dense encoder features as extra tokens instead of cross-attention. A speech study found no clear advantage of prepending over cross-attention.
- **Cross-attention:** the standard encoder-decoder bridge (T5, Whisper, PaLI).
- **Retriever plus generator:** an encoder for the index, a decoder for the answer (RAG, RETRO; RETRO matches GPT-3 on the Pile with 25× fewer parameters using a 2T-token database).
- **Small model plus big model at inference:** speculative sampling uses a draft model to propose and the target to verify, preserving the target distribution, 2–2.5× faster decoding with Chinchilla 70B.

## Decision guide

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Decision guide by output. A label or vector leads to encoder-only. Free text leads to decoder-only. Text conditioned on an input leads to encoder-decoder.">
<defs><marker id="r239d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="14" width="200" height="36" rx="6"/>
<text class="h" x="250" y="37" text-anchor="middle">What is the output?</text>
<path class="ln" d="M250,50 V70 H85 V96" marker-end="url(#r239d5a)"/>
<path class="ln" d="M250,50 V96" marker-end="url(#r239d5a)"/>
<path class="ln" d="M250,50 V70 H415 V96" marker-end="url(#r239d5a)"/>
<rect class="bxo" x="10" y="96" width="150" height="56" rx="6"/>
<text class="h" x="85" y="118" text-anchor="middle">label / vector</text>
<text class="s" x="85" y="136" text-anchor="middle">encoder-only + head</text>
<rect class="bxo" x="175" y="96" width="150" height="56" rx="6"/>
<text class="h" x="250" y="118" text-anchor="middle">free text</text>
<text class="s" x="250" y="136" text-anchor="middle">decoder-only</text>
<rect class="bxo" x="340" y="96" width="150" height="56" rx="6"/>
<text class="h" x="415" y="118" text-anchor="middle">text from input</text>
<text class="s" x="415" y="136" text-anchor="middle">encoder-decoder</text>
<text class="s m" x="85" y="172" text-anchor="middle">BERT · E5 · ModernBERT</text>
<text class="s m" x="250" y="172" text-anchor="middle">GPT · Llama · PaLM</text>
<text class="s m" x="415" y="172" text-anchor="middle">T5 · Whisper · BART</text>
<rect class="bx" x="20" y="200" width="460" height="64" rx="6"/>
<text class="s" x="40" y="224">Many documents? Bi-encoder to fetch, reranker to score.</text>
<text class="s" x="40" y="244">Decoder checkpoint? Adapt it instead of retraining.</text>
</svg>
<figcaption>Start from the shape of the output, then measure on your own task.</figcaption>
</figure>

A short version:

- Output is a label, a span, a score or a vector over the whole input → encoder-only, plus a head. For search: bi-encoder index, cross-encoder rerank.
- Output is free text, open-ended, or you want one model for many tasks with in-context learning → decoder-only.
- Input and output are distinct and the output is short and conditioned on a long input (translation, summary, speech, OCR, tool calls) → encoder-decoder.
- You already have a decoder-only checkpoint and want the encoder's bidirectional input → adapt (T5Gemma) or use prefix LM.
- You care more about inference cost than training cost at a fixed quality → encoder-decoder with a small decoder (9B-2B) is the interesting corner.

Then measure. Every comparison above agrees on the qualitative split (encoders for understanding, decoders for generation) and disagrees on the magnitude, because the magnitude depends on data, compute, finetuning and what is being scored.

## Fact sheet

- The mask decides parallelism: bidirectional is one matmul over S²; causal is a triangle but cacheable; encoder-decoder is S² once plus T² + TS incrementally.
- At equal training FLOPs, T5's encoder-decoder had 2P parameters but the same step time as a P decoder-only; cross-attention is about 10% of parameters.
- T5 equal compute: GLUE 83.28 (enc-dec) vs 81.82 (prefix) vs 74.70 (LM); SQuAD 80.88 vs 78.94 vs 61.14.
- MLM trains on 15% of tokens; ELECTRA and causal LM train on all of them.
- Encoder-only wins classification and retrieval; decoder-only wins generation; encoder-decoder wins conditional generation at short output lengths.
- Decoder-only dominates the pretraining compute-optimal frontier; encoder-decoder often wins after instruction tuning on inference efficiency.
- Adaptation (decoder to encoder-decoder) beats from-scratch at small and medium scale.

## Myths

- **"Encoder-decoder is obsolete."** Translation, speech, OCR and multimodal models still use it, and T5Gemma shows adaptation is competitive at small sizes.
- **"BERT is useless for search."** It is the backbone of both bi-encoder retrieval and cross-encoder reranking.
- **"Decoder-only is strictly better."** It is better on the pretraining frontier, not on every metric; after instruction tuning the encoder-decoder can lead on quality per inference FLOP.
- **"The mask is the whole story."** UL2 found the denoiser matters more than the backbone.
- **"You must choose before pretraining."** You can convert a decoder-only checkpoint (T5Gemma), though conversion after the fact is weaker than choosing right (Ettin).

## Open questions

- How far does the inference-efficiency advantage of encoder-decoder hold at 10B+ with long prompts?
- Do instruction-tuned decoder-only models close the retrieval gap, or will bi-encoder encoders stay?
- Best objective for small encoder-decoders: UL2 vs PrefixLM depends on the metric.
- Can hybrid attention (local/global, like ModernBERT) change the S² cost enough to change the paradigm choice?

## Sources

- Vaswani et al., Attention Is All You Need, arXiv:1706.03762
- Raffel et al., T5, arXiv:1910.10683
- Devlin et al., BERT, arXiv:1810.04805
- Brown et al., GPT-3, arXiv:2005.14165
- Lewis et al., BART, arXiv:1910.13461
- Dong et al., UniLM, arXiv:1905.03197
- Yang et al., XLNet, arXiv:1906.08237
- Liu et al., RoBERTa, arXiv:1907.11692
- Joshi et al., SpanBERT, arXiv:1907.10529
- Clark et al., ELECTRA, arXiv:2003.10555
- Lan et al., ALBERT, arXiv:1909.11942
- He et al., DeBERTa, arXiv:2006.03654
- Warner et al., ModernBERT, arXiv:2412.13663
- Tay et al., UL2, arXiv:2205.05131
- Chung et al., Scaling Instruction-Finetuned Language Models (Flan-T5), arXiv:2210.11416
- Wang et al., What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization?, arXiv:2204.05832
- Zhang et al., RedLLM, arXiv:2510.26622
- Weller et al., Ettin, arXiv:2507.11412
- Zhang et al., T5Gemma, arXiv:2504.06225
- Zhang et al., T5Gemma 2, arXiv:2512.14856
- Chowdhery et al., PaLM, arXiv:2204.02311
- Touvron et al., Llama, arXiv:2302.13971
- Xue et al., mT5, arXiv:2010.11934
- Zhang et al., PEGASUS, arXiv:1912.08777
- Radford et al., Whisper, arXiv:2212.04356
- Chen et al., PaLI, arXiv:2209.06794
- Reimers and Gurevych, Sentence-BERT, arXiv:1908.10084
- Karpukhin et al., DPR, arXiv:2004.04906
- Nogueira and Cho, Passage Re-ranking with BERT, arXiv:1901.04085
- Lewis et al., RAG, arXiv:2005.11401
- Borgeaud et al., RETRO, arXiv:2112.04426
- Wang et al., E5, arXiv:2212.03533
- Xiao et al., BGE, arXiv:2309.07597
- Li et al., GTE, arXiv:2308.03281
- Chen et al., Accelerating Large Language Model Decoding with Speculative Sampling, arXiv:2302.01318
- Lam et al., Prepending or Cross-Attention for Speech-to-Text?, arXiv:2501.02370
- Hoffmann et al., Chinchilla, arXiv:2203.15556

## Related notes

- `content/book/ch10/04-bert-gpt-the-two-paradigms.md` in this repo: the long read on BERT and GPT as the two paradigms.
- Topics 237 and 238 in the same section: encoder and decoder pretraining objectives.
