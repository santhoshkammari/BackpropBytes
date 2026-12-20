# 235 — Encoder family: BERT → RoBERTa / ALBERT / DeBERTa → ModernBERT

**Part:** 06 Sequence Models & Transformers > Pretraining Paradigms: Encoder, Decoder, Encoder-Decoder > Encoder family: BERT → RoBERTa / ALBERT / DeBERTa → ModernBERT
**Status:** done
**Started:** 2026-12-21
**Method:** Long read (content/book/ch10/04-bert-gpt-the-two-paradigms.md) → primary papers (Transformer, BERT, RoBERTa, ALBERT, DeBERTa, DeBERTaV3, ModernBERT) → report

## The one idea

An encoder-only model reads the whole sentence at once and turns each token into a vector that depends on both its left and its right context. You pretrain that reader on raw text with a fill-in-the-blank objective, then throw away the pretraining head and bolt on a small task head. That recipe (pretrain, then fine-tune) is the subject of topic 234; this topic follows the encoder branch of it from BERT to ModernBERT.

The encoder is a representation machine: text in, one vector per token out. It does not generate text left to right. That is exactly what you want for classification, tagging, span extraction, retrieval and reranking.

## The encoder stack

An encoder is a stack of identical Transformer blocks (Vaswani et al., 2017: https://arxiv.org/abs/1706.03762). Each block has two sublayers:

1. **Multi-head self-attention.** Every position forms a query, key and value; attention mixes information from other positions. In an encoder there is no causal mask, so every position can see every other position, including future ones.
2. **Position-wise feed-forward network.** Two linear layers with a nonlinearity, applied independently to each position. In the original paper: 512 → 2048 → 512 with ReLU.

Each sublayer is wrapped in a residual connection and a LayerNorm. The original Transformer used **Post-LN** (`x = LN(x + Sublayer(x))`), which needs learning-rate warm-up to train reliably. **Pre-LN** (`x = x + Sublayer(LN(x))`, plus a final LN) puts the norm inside the residual branch; it trains more stably and made warm-up unnecessary in the study by Xiong et al. (2020: https://arxiv.org/abs/2002.04745). BERT is Post-LN; ModernBERT is Pre-LN.

The encoder half of the original Transformer had N = 6 layers, d_model = 512, 8 heads of width 64, and d_ff = 2048. BERT scaled that up to 12 layers × 768 (base, 110M parameters) and 24 layers × 1024 (large, 340M) (BERT: https://arxiv.org/abs/1810.04805).

<figure class="dg">
<svg viewBox="0 0 460 246" role="img" aria-label="Two five by five attention grids. On the left, the BERT encoder, every cell is shaded because each token can attend to all tokens. On the right, the GPT decoder, only the diagonal and lower triangle are shaded because each token can attend only to itself and earlier tokens.">
<text class="h" x="20" y="22">One block, two masks</text>
<text class="s m" x="120" y="46" text-anchor="middle">encoder (BERT): full</text>
<text class="s m" x="350" y="46" text-anchor="middle">decoder (GPT): causal</text>
<rect class="bxa" x="70" y="60" width="18" height="18"/><rect class="bxa" x="90" y="60" width="18" height="18"/><rect class="bxa" x="110" y="60" width="18" height="18"/><rect class="bxa" x="130" y="60" width="18" height="18"/><rect class="bxa" x="150" y="60" width="18" height="18"/>
<rect class="bxa" x="70" y="80" width="18" height="18"/><rect class="bxa" x="90" y="80" width="18" height="18"/><rect class="bxa" x="110" y="80" width="18" height="18"/><rect class="bxa" x="130" y="80" width="18" height="18"/><rect class="bxa" x="150" y="80" width="18" height="18"/>
<rect class="bxa" x="70" y="100" width="18" height="18"/><rect class="bxa" x="90" y="100" width="18" height="18"/><rect class="bxa" x="110" y="100" width="18" height="18"/><rect class="bxa" x="130" y="100" width="18" height="18"/><rect class="bxa" x="150" y="100" width="18" height="18"/>
<rect class="bxa" x="70" y="120" width="18" height="18"/><rect class="bxa" x="90" y="120" width="18" height="18"/><rect class="bxa" x="110" y="120" width="18" height="18"/><rect class="bxa" x="130" y="120" width="18" height="18"/><rect class="bxa" x="150" y="120" width="18" height="18"/>
<rect class="bxa" x="70" y="140" width="18" height="18"/><rect class="bxa" x="90" y="140" width="18" height="18"/><rect class="bxa" x="110" y="140" width="18" height="18"/><rect class="bxa" x="130" y="140" width="18" height="18"/><rect class="bxa" x="150" y="140" width="18" height="18"/>
<rect class="bxa" x="300" y="60" width="18" height="18"/><rect class="bx dash" x="320" y="60" width="18" height="18"/><rect class="bx dash" x="340" y="60" width="18" height="18"/><rect class="bx dash" x="360" y="60" width="18" height="18"/><rect class="bx dash" x="380" y="60" width="18" height="18"/>
<rect class="bxa" x="300" y="80" width="18" height="18"/><rect class="bxa" x="320" y="80" width="18" height="18"/><rect class="bx dash" x="340" y="80" width="18" height="18"/><rect class="bx dash" x="360" y="80" width="18" height="18"/><rect class="bx dash" x="380" y="80" width="18" height="18"/>
<rect class="bxa" x="300" y="100" width="18" height="18"/><rect class="bxa" x="320" y="100" width="18" height="18"/><rect class="bxa" x="340" y="100" width="18" height="18"/><rect class="bx dash" x="360" y="100" width="18" height="18"/><rect class="bx dash" x="380" y="100" width="18" height="18"/>
<rect class="bxa" x="300" y="120" width="18" height="18"/><rect class="bxa" x="320" y="120" width="18" height="18"/><rect class="bxa" x="340" y="120" width="18" height="18"/><rect class="bxa" x="360" y="120" width="18" height="18"/><rect class="bx dash" x="380" y="120" width="18" height="18"/>
<rect class="bxa" x="300" y="140" width="18" height="18"/><rect class="bxa" x="320" y="140" width="18" height="18"/><rect class="bxa" x="340" y="140" width="18" height="18"/><rect class="bxa" x="360" y="140" width="18" height="18"/><rect class="bxa" x="380" y="140" width="18" height="18"/>
<text class="s m" x="20" y="182">rows = the token asking,</text>
<text class="s m" x="20" y="198">columns = the token read</text>
<rect class="bxa" x="20" y="212" width="14" height="14"/><text class="s m" x="40" y="223">can attend</text>
<rect class="bx dash" x="130" y="212" width="14" height="14"/><text class="s m" x="150" y="223">blocked by the mask</text>
</svg>
<figcaption>Same block, different mask: the encoder fills the whole attention matrix, the decoder keeps only the past.</figcaption>
</figure>

## BERT: the fill-in-the-blank reader

### Input: three embeddings and two special tokens

BERT's input for one token is the sum of three learned embeddings (BERT: https://arxiv.org/abs/1810.04805):

- **Token embedding**: from a 30k WordPiece vocabulary (Wu et al., 2016: https://arxiv.org/abs/1609.08144). Subwords keep the vocabulary small and handle rare words; continuation pieces are written with `##` in BERT's implementation.
- **Segment embedding**: A or B, so the model knows which sentence a token came from.
- **Position embedding**: learned absolute position 0 to 511.

`[CLS]` sits first, `[SEP]` separates the two segments and ends the sequence. The `[CLS]` output is used as the whole-sequence summary. The maximum length is 512 tokens.

Two details make the tokenizer worth knowing: WordPiece picks merges that maximize the likelihood of the training text, not merges by frequency alone, and a single rare word can become many pieces, which eats the 512-token budget.

<figure class="dg">
<svg viewBox="0 0 430 300" role="img" aria-label="A token's input vector is the sum of a token embedding row for CLS, the, cat, SEP, a segment embedding row A, A, A, B, and a position embedding row 0, 1, 2, 3. The sum goes into the BERT encoder and comes out as contextual vectors of shape batch by time by 768.">
<text class="h" x="20" y="22">One token = three embeddings added</text>
<text class="s m" x="20" y="50">token</text>
<rect class="bx" x="90" y="34" width="64" height="28"/><text class="s mono" x="122" y="53" text-anchor="middle">[CLS]</text>
<rect class="bx" x="154" y="34" width="64" height="28"/><text class="s mono" x="186" y="53" text-anchor="middle">the</text>
<rect class="bx" x="218" y="34" width="64" height="28"/><text class="s mono" x="250" y="53" text-anchor="middle">cat</text>
<rect class="bx" x="282" y="34" width="64" height="28"/><text class="s mono" x="314" y="53" text-anchor="middle">[SEP]</text>
<text class="s m" x="20" y="100">segment</text>
<rect class="bx" x="90" y="84" width="64" height="28"/><text class="s mono" x="122" y="103" text-anchor="middle">A</text>
<rect class="bx" x="154" y="84" width="64" height="28"/><text class="s mono" x="186" y="103" text-anchor="middle">A</text>
<rect class="bx" x="218" y="84" width="64" height="28"/><text class="s mono" x="250" y="103" text-anchor="middle">A</text>
<rect class="bx" x="282" y="84" width="64" height="28"/><text class="s mono" x="314" y="103" text-anchor="middle">B</text>
<text class="s m" x="20" y="150">position</text>
<rect class="bx" x="90" y="134" width="64" height="28"/><text class="s mono" x="122" y="153" text-anchor="middle">0</text>
<rect class="bx" x="154" y="134" width="64" height="28"/><text class="s mono" x="186" y="153" text-anchor="middle">1</text>
<rect class="bx" x="218" y="134" width="64" height="28"/><text class="s mono" x="250" y="153" text-anchor="middle">2</text>
<rect class="bx" x="282" y="134" width="64" height="28"/><text class="s mono" x="314" y="153" text-anchor="middle">3</text>
<text class="l" x="76" y="79">+</text>
<text class="l" x="76" y="129">+</text>
<defs><marker id="t235f2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M218,166 V196" marker-end="url(#t235f2a)"/>
<rect class="bxa" x="115" y="196" width="200" height="34" rx="6"/><text x="215" y="218" text-anchor="middle">BERT encoder · 12 layers</text>
<path class="ln" d="M215,230 V252" marker-end="url(#t235f2a)"/>
<text class="s mono m" x="215" y="272" text-anchor="middle">(batch, 512, 768)</text>
</svg>
<figcaption>The three embedding tables are summed, not concatenated; `[CLS]` and `[SEP]` are just learned rows in the token table.</figcaption>
</figure>

### Pretraining: masked language modeling

BERT corrupts the input and asks the model to restore it. For every sequence, 15% of tokens are selected at random. Of the selected tokens (BERT: https://arxiv.org/abs/1810.04805):

- **80%** become `[MASK]`.
- **10%** become a random vocabulary token.
- **10%** stay unchanged.

The loss is cross-entropy on the original token, computed only at the selected positions. Nothing else in the sequence is supervised.

Why the odd 80/10/10 split? `[MASK]` never appears during fine-tuning, so a model trained only on `[MASK]` would learn to ignore unmasked tokens and would face a distribution mismatch at fine-tuning time. Replacing some tokens with random words forces the model to keep a representation of every token (it cannot know which ones are corrupted), and keeping some unchanged teaches it to trust the input when it is right. The cost is that only 15% of positions produce a gradient, which makes MLM slower to converge than a left-to-right LM that gets a loss at every position.

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="Fifteen percent of tokens are selected, then split three ways: 80 percent become the MASK token, 10 percent become a random word, and 10 percent stay the same. The loss always predicts the original word, and MASK never appears at fine-tuning time.">
<defs><marker id="t235f3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">15% chosen, then split 80 / 10 / 10</text>
<rect class="bxa" x="150" y="36" width="160" height="32" rx="6"/><text x="230" y="57" text-anchor="middle">15% of tokens</text>
<path class="ln" d="M230,68 V82 H85 V96" marker-end="url(#t235f3a)"/>
<path class="ln" d="M230,68 V96" marker-end="url(#t235f3a)"/>
<path class="ln" d="M230,68 V82 H375 V96" marker-end="url(#t235f3a)"/>
<rect class="bxw" x="20" y="96" width="130" height="58" rx="6"/><text class="h" x="85" y="117" text-anchor="middle">[MASK]</text><text class="s m" x="85" y="135" text-anchor="middle">80%</text><text class="s mono m" x="85" y="149" text-anchor="middle">cat → [MASK]</text>
<rect class="bx" x="165" y="96" width="130" height="58" rx="6"/><text class="h" x="230" y="117" text-anchor="middle">random</text><text class="s m" x="230" y="135" text-anchor="middle">10%</text><text class="s mono m" x="230" y="149" text-anchor="middle">cat → sofa</text>
<rect class="bxo" x="310" y="96" width="130" height="58" rx="6"/><text class="h" x="375" y="117" text-anchor="middle">unchanged</text><text class="s m" x="375" y="135" text-anchor="middle">10%</text><text class="s mono m" x="375" y="149" text-anchor="middle">cat → cat</text>
<text class="s" x="20" y="186">In all three cases the target is the original token,</text>
<text class="s" x="20" y="204">so the model cannot just learn "predict where [MASK] is".</text>
<text class="s wa" x="20" y="228">[MASK] never appears during fine-tuning.</text>
</svg>
<figcaption>The corruption is a regularizer as much as a task: it teaches the model to use every token, masked or not.</figcaption>
</figure>

### Next sentence prediction, and why it failed

BERT also trained on **NSP**: give it two segments A and B, and ask whether B really followed A in the corpus. Half the pairs were real, half had B drawn at random, and a binary head on `[CLS]` predicted the answer. The motivation was that question answering and natural language inference need to reason about relationships between sentences (BERT: https://arxiv.org/abs/1810.04805).

It did not survive scrutiny:

- **It is too easy.** NSP accuracy reaches about 97–98% by the end of pretraining (BERT paper), so the task stops providing useful gradient.
- **Topic leaks the label.** A random B usually comes from a different document, so the model can solve "is B next?" by spotting a topic change instead of learning entailment or coreference.
- **One vector carries too much.** The entire pair relationship is squeezed through `[CLS]`, which is a narrow bottleneck.
- **The controlled ablation disagreed.** BERT's own ablation reported that NSP helped QNLI, MNLI and SQuAD, but RoBERTa re-ran the comparison with everything else fixed and found that dropping NSP matched or slightly improved downstream scores (RoBERTa: https://arxiv.org/abs/1907.11692). A single ablation under one recipe can point the wrong way.

ALBERT kept the idea but made it harder: **SOP** (sentence order prediction) takes two consecutive segments from the same document and asks whether their order was swapped. Topic cannot solve it, and ALBERT's SOP model scores 86.5% on SOP but only 78.9% on NSP, while an NSP model scores 52% on SOP, near random (ALBERT: https://arxiv.org/abs/1909.11942). ModernBERT dropped the task entirely.

### Fine-tuning: swap the head

Pretraining learns the body. Fine-tuning throws away the MLM head and attaches a small task head to the same body (BERT: https://arxiv.org/abs/1810.04805):

- **Sequence classification** (sentiment, entailment): take the `[CLS]` vector, one linear layer to class logits.
- **Token tagging** (NER, POS): one linear layer per position.
- **Span question answering**: two learnable vectors score every position as a start and as an end; the answer is the best start/end pair. Loss is the sum of two cross-entropies.
- **Regression / similarity** (STS-B): a linear head on `[CLS]` trained with a regression loss.

Typical BERT fine-tuning is 3 epochs with learning rates 2e-5 to 5e-5, batch 16 or 32 and dropout 0.1. BERT-large reached a GLUE average of 80.5 on the test leaderboard at release, up from the previous state of the art (BERT: https://arxiv.org/abs/1810.04805).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Three tasks share one BERT body. Classification sends a sentence pair to CLS and a linear layer. Tagging sends tokens to a per-token linear layer. Question answering sends question and document to start and end vectors that pick a span.">
<defs><marker id="t235f4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same body, different head</text>
<text class="h" x="20" y="68">classify</text><text class="s mono m" x="20" y="86">the movie was great</text>
<text class="h" x="20" y="138">tag</text><text class="s mono m" x="20" y="156">John lives in Paris</text>
<text class="h" x="20" y="208">answer</text><text class="s mono m" x="20" y="226">where is Paris ?</text>
<path class="ln" d="M128,80 H150" marker-end="url(#t235f4a)"/>
<path class="ln" d="M128,150 H150" marker-end="url(#t235f4a)"/>
<path class="ln" d="M128,220 H150" marker-end="url(#t235f4a)"/>
<rect class="bxa" x="150" y="50" width="110" height="180" rx="6"/><text x="205" y="134" text-anchor="middle">BERT</text><text class="s m" x="205" y="152" text-anchor="middle">body</text>
<path class="ln" d="M260,80 H275" marker-end="url(#t235f4a)"/>
<path class="ln" d="M260,150 H275" marker-end="url(#t235f4a)"/>
<path class="ln" d="M260,220 H275" marker-end="url(#t235f4a)"/>
<rect class="bx" x="275" y="60" width="185" height="40" rx="6"/><text class="s" x="367" y="77" text-anchor="middle">linear on [CLS]</text><text class="s m" x="367" y="93" text-anchor="middle">pos / neg</text>
<rect class="bx" x="275" y="130" width="185" height="40" rx="6"/><text class="s" x="367" y="147" text-anchor="middle">linear per token</text><text class="s mono m" x="367" y="163" text-anchor="middle">B-PER O O B-LOC</text>
<rect class="bx" x="275" y="200" width="185" height="40" rx="6"/><text class="s" x="367" y="217" text-anchor="middle">start + end vectors</text><text class="s m" x="367" y="233" text-anchor="middle">span = Paris</text>
<text class="s m" x="20" y="258">The pretraining head is discarded; only the body is shared.</text>
</svg>
<figcaption>The task lives in the head: a linear layer is often all that separates classification, tagging and span extraction.</figcaption>
</figure>

## The family after BERT

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="Timeline: BERT 2019 with MLM and NSP, RoBERTa 2019 with no NSP and more data, ALBERT 2019 with shared layers and SOP, DeBERTa 2020 with disentangled attention, DeBERTaV3 2021 with replaced-token detection, ModernBERT 2024 with rotary positions and 8192-token context.">
<path class="ln" d="M64,36 V284"/>
<circle class="fa" cx="64" cy="48" r="4"/><text class="h" x="80" y="44">BERT (2019)</text><text class="s m" x="80" y="62">MLM + NSP · bidirectional · 16 GB text</text>
<circle class="fa" cx="64" cy="92" r="4"/><text class="h" x="80" y="88">RoBERTa (2019)</text><text class="s m" x="80" y="106">no NSP · 160 GB · dynamic masking</text>
<circle class="fa" cx="64" cy="136" r="4"/><text class="h" x="80" y="132">ALBERT (2019)</text><text class="s m" x="80" y="150">shared layers · factorized embeddings · SOP</text>
<circle class="fa" cx="64" cy="180" r="4"/><text class="h" x="80" y="176">DeBERTa (2020)</text><text class="s m" x="80" y="194">disentangled attention · relative positions</text>
<circle class="fa" cx="64" cy="224" r="4"/><text class="h" x="80" y="220">DeBERTaV3 (2021)</text><text class="s m" x="80" y="238">replaced-token detection · GDES</text>
<circle class="fa" cx="64" cy="268" r="4"/><text class="h" x="80" y="264">ModernBERT (2024)</text><text class="s m" x="80" y="282">RoPE · local/global · 8192 context</text>
</svg>
<figcaption>Six stops on one branch: the block stays a Transformer encoder while the objective, positions and efficiency change.</figcaption>
</figure>

### RoBERTa: BERT done right (same architecture)

RoBERTa keeps BERT's architecture exactly and changes the training recipe (RoBERTa: https://arxiv.org/abs/1907.11692):

- **More data**: 160 GB of text instead of BERT's 16 GB (BookCorpus + Wikipedia + CC-News + OpenWebText + Stories).
- **Dynamic masking**: the mask is generated fresh for each epoch, not fixed once per example.
- **No NSP**, just contiguous sentences packed into full 512-token sequences.
- **Bigger batches**: 8K sequences, with more steps (100K → 300K → 500K).
- **Byte-level BPE**, 50k vocabulary, instead of WordPiece.

RoBERTa-large (355M) reached a GLUE test average of 88.5, about eight points above BERT-large, with the same block. The lesson is blunt: at this scale, the data and objective choices matter as much as the architecture, and conclusions about a training trick are only as good as the controlled comparison behind them.

### ALBERT: a smaller BERT

ALBERT attacks parameter count, not compute (ALBERT: https://arxiv.org/abs/1909.11942):

- **Factorized embeddings**: project the vocabulary into a small embedding space E = 128, then up to the hidden size H: V × E followed by E × H. With a 30k vocabulary and H = 768, that is a big cut.
- **Cross-layer parameter sharing**: every layer reuses the same attention and FFN weights. Depth becomes free in parameters, though not in FLOPs.
- **SOP** instead of NSP, as described above.

ALBERT-base is 12M parameters, large 18M, xlarge 60M and xxlarge 235M. ALBERT-xxlarge reached a GLUE average of 89.4. The catch: fewer parameters does not mean less compute. The hidden size is still large, so training and inference cost stays close to a normal model of that width; ALBERT trades parameters for depth and width, not for speed.

### DeBERTa: where does position go?

DeBERTa changes how attention sees position (DeBERTa: https://arxiv.org/abs/2006.03654). Instead of adding a position vector to the token and mixing them, each token has a **content** vector and a **relative-position** vector, and the attention score is the sum of three terms:

- content-to-content: what word i is, times what word j is;
- content-to-position: word i's content against the relative position of j;
- position-to-content: relative position of i against word j's content.

The position-to-position term is dropped; the authors found it added little. Relative positions are indexed by the offset j − i, clipped to a maximum distance.

Relative position alone cannot express some things (e.g., the absolute order needed by certain tasks), so DeBERTa adds an **Enhanced Mask Decoder** that injects absolute positions just before the MLM softmax, not in every attention layer. For fine-tuning, **SiFT** (scale-invariant fine-tuning) applies layer normalization to the word embeddings. DeBERTa-1.5B (48 layers, hidden 1536, 24 heads) reached SuperGLUE scores above the human baseline (89.9 single model, 90.3 ensemble, vs 89.8 human).

### DeBERTaV3: replaced-token detection

DeBERTaV3 swaps MLM for **RTD**, the ELECTRA objective (DeBERTaV3: https://arxiv.org/abs/2111.09543; ELECTRA: https://arxiv.org/abs/2003.10555). A small **generator** (an MLM model, half the discriminator's depth) replaces some tokens; the **discriminator** then labels every token as original or replaced. Now every position gives a training signal, not just the 15% that were masked.

Sharing token embeddings between generator and discriminator causes a tug of war: the MLM loss pulls semantically similar tokens together, while the RTD loss pushes them apart to make the binary decision easier. DeBERTaV3's **GDES** (gradient-disentangled embedding sharing) keeps the shared vocabulary but stops the discriminator's gradient from flowing into the generator's embeddings:

`E_D = sg(E_G) + E_Δ`

where `sg` is stop-gradient and `E_Δ` is a residual initialized at zero. The generator learns from MLM only, the discriminator learns from RTD through `E_Δ`, and at the end `E_D = E_G + E_Δ` is saved. DeBERTaV3-large reached a GLUE average of 91.37, 1.37 above DeBERTa and 1.91 above ELECTRA.

### ModernBERT: the 2024 rebuild

ModernBERT (Answer.AI + LightOn, December 2024: https://arxiv.org/abs/2412.13663) keeps the encoder idea and replaces the parts that aged:

- **Positions**: rotary position embeddings (RoPE) instead of learned absolute positions.
- **Block**: GeGLU instead of ReLU FFN, pre-LN, an extra LayerNorm after the embedding, and no bias terms.
- **Attention**: alternating local and global layers. Most layers use a 128-token sliding window; every third layer is global. This makes cost grow much more slowly with length.
- **Efficiency**: unpadding (pad tokens removed, sequences packed together) plus FlashAttention 3 on Hopper and 2 elsewhere.
- **Context**: native 8192 tokens, instead of BERT's 512.
- **Objective**: MLM with 30% masking, no NSP.

Sizes are 149M (22 layers) and 395M (28 layers), trained on 2T tokens with a 50,368-token BPE vocabulary. The report measured roughly 2× the throughput of DeBERTaV3 and 2–3× the next-fastest encoder at 8k context. The lesson: the encoder block survived, but long context and kernel-level efficiency are what a 2024 encoder is for.

<figure class="dg">
<svg viewBox="0 0 460 230" role="img" aria-label="Ten token cells. A bracket under three cells marks the 128-token local window. A bracket over all cells marks the global layer that every third layer uses. Layer order repeats local, local, global.">
<text class="h" x="20" y="22">ModernBERT: mostly local, sometimes global</text>
<rect class="bx" x="30" y="40" width="34" height="28"/><text class="s mono m" x="47" y="59" text-anchor="middle">t1</text>
<rect class="bx" x="66" y="40" width="34" height="28"/><text class="s mono m" x="83" y="59" text-anchor="middle">t2</text>
<rect class="bx" x="102" y="40" width="34" height="28"/><text class="s mono m" x="119" y="59" text-anchor="middle">t3</text>
<rect class="bx" x="138" y="40" width="34" height="28"/><text class="s mono m" x="155" y="59" text-anchor="middle">t4</text>
<rect class="bxa" x="174" y="40" width="34" height="28"/><text class="s mono m" x="191" y="59" text-anchor="middle">t5</text>
<rect class="bx" x="210" y="40" width="34" height="28"/><text class="s mono m" x="227" y="59" text-anchor="middle">t6</text>
<rect class="bx" x="246" y="40" width="34" height="28"/><text class="s mono m" x="263" y="59" text-anchor="middle">t7</text>
<rect class="bx" x="282" y="40" width="34" height="28"/><text class="s mono m" x="299" y="59" text-anchor="middle">t8</text>
<rect class="bx" x="318" y="40" width="34" height="28"/><text class="s mono m" x="335" y="59" text-anchor="middle">t9</text>
<rect class="bx" x="354" y="40" width="34" height="28"/><text class="s mono m" x="371" y="59" text-anchor="middle">t10</text>
<path class="la" d="M138,74 V82 H246 V74"/>
<text class="s ac" x="192" y="100" text-anchor="middle">local window (128 tokens)</text>
<path class="lo" d="M30,124 V116 H390 V124"/>
<text class="s ok" x="210" y="142" text-anchor="middle">every 3rd layer: all tokens</text>
<text class="s m" x="20" y="176">layers: local, local, global, local, local, global …</text>
<text class="s m" x="20" y="198">Packing removes padding; FlashAttention makes long input fast.</text>
</svg>
<figcaption>Most layers only look 128 tokens around each position; every third layer looks everywhere, which keeps long documents connected.</figcaption>
</figure>

## What stayed, what changed

Stayed: the encoder block (attention + FFN + residual + norm, no causal mask), the interface (one vector per token), and the pretrain-then-fine-tune recipe.

Changed:

- **Objective**: MLM → RTD (DeBERTaV3) → MLM again (ModernBERT).
- **Auxiliary task**: NSP → SOP → nothing.
- **Positions**: learned absolute (BERT) → relative (DeBERTa) → rotary (ModernBERT).
- **Scale**: 16 GB of text and 512 tokens (BERT) → 160 GB (RoBERTa) → 2T tokens and 8192 tokens (ModernBERT).
- **Efficiency**: bigger batches, dynamic masking, packing, better kernels.

## Common pitfalls

- **An encoder is not a decoder.** No causal mask means it cannot generate left to right natively; it is for understanding, tagging and span extraction (though span-infilling variants exist).
- **`[MASK]` is a training artifact.** Do not feed it at inference and expect sensible behavior.
- **`[PAD]` must be masked.** Otherwise padding tokens enter attention and pooling. Segment ids only matter for sentence-pair inputs.
- **`[CLS]` is not a sentence embedding out of the box.** Without fine-tuning it is weak; mean pooling or a sentence-embedding fine-tune works much better for similarity and retrieval.
- **Parameter count is not compute.** ALBERT's 12M parameters still run at 768-wide compute; ModernBERT's gains come from attention shape and kernels, not just size.
- **Small ablations can mislead.** NSP looked helpful in BERT's ablation and useless in RoBERTa's controlled one.

## Sources

- Vaswani et al., *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- Devlin et al., *BERT*: https://arxiv.org/abs/1810.04805
- Liu et al., *RoBERTa*: https://arxiv.org/abs/1907.11692
- Lan et al., *ALBERT*: https://arxiv.org/abs/1909.11942
- He et al., *DeBERTa*: https://arxiv.org/abs/2006.03654
- He et al., *DeBERTaV3*: https://arxiv.org/abs/2111.09543
- Warner et al., *ModernBERT*: https://arxiv.org/abs/2412.13663
- Wu et al., *Google's Neural Machine Translation System* (WordPiece): https://arxiv.org/abs/1609.08144
- Xiong et al., *On Layer Normalization in the Transformer Architecture*: https://arxiv.org/abs/2002.04745
- Clark et al., *ELECTRA*: https://arxiv.org/abs/2003.10555
