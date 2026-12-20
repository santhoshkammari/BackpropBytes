# 223 — Encoder-decoder with RNNs

**Part:** Sequence Models & Transformers > Seq2Seq and the Birth of Attention > Encoder-decoder with RNNs
**Status:** done
**Started:** 2026-12-21
**Method:** read the section's long read and the two 2014 seq2seq papers, then the 2015 follow-ups on training and decoding; wrote the mechanism out by hand and checked every number against the source.

## What we are looking at

An **encoder-decoder** (also called **seq2seq**) network maps one variable-length sequence to another: one RNN reads the input and ends with a summary vector, a second RNN starts from that vector and writes the output one token at a time. It is the 2014 architecture that made neural machine translation work end to end, and the thing attention was invented to fix.

What it models is a conditional distribution, not one fixed string:

`p(y1, …, yT' | x1, …, xT) = Π_t p(y_t | y_<t, x)`

The input and output lengths `T` and `T'` are independent. The encoder turns `x` into a vector `c`; the decoder turns `c` into a distribution over every possible output sequence. Training maximizes the log-probability of the correct translation. Inference searches for the most likely output under the model.

## A Tiny Translation Problem

The running example in this section is short Spanish cooking instructions translated into English, with a toy vocabulary:

| Spanish | English |
|---|---|
| corta las cebollas | chop the onions |
| mezcla las especias | mix the spices |
| cocina las cebollas | cook the onions |

Six content words per language, seven tokens per side once `<EOS>` is counted. The example is small enough to trace by hand, and it has every difficulty the real task has in miniature:

- **The lengths can differ.** Spanish and English versions of the same instruction are not guaranteed to have the same token count.
- **The alignment is unknown.** Nothing tells the model that "corta" corresponds to "chop" and "cebollas" to "onions"; it has to learn the mapping from sentence pairs.
- **The order can change.** Spanish adjective-noun order, verb placement and pronoun clitics do not match English. The model cannot assume position-by-position copying.
- **The output is chosen from all possible strings.** At each step there are `V` choices, so a 20-token translation has `V^20` candidates. The model defines a probability for each, and decoding has to search that space.

A single RNN that reads one token and writes one token per step cannot solve this: it is forced to commit to an output before it has read the rest of the input, and it has no place to store a whole sentence while writing. The fix is to split the job into a reading stage and a writing stage.

## Two RNNs Stitched Together

The encoder is an RNN over the source sentence:

`h_t = f_enc(x_t, h_{t-1})`, with `c = q(h_1, …, h_T)`.

The simplest choice is `q = last hidden state`, `c = h_T`: the final state is the summary. Cho et al. additionally put a `tanh(V h_T)` projection on it. The decoder is another RNN, run over the target side:

`s_t = f_dec(y_{t-1}, c, s_{t-1})`, `p(y_t | y_<t, x) = softmax(W_o s_t)`.

The decoder is an RNN language model conditioned on `c`. It starts from a start token, emits one word per step, feeds the emitted word back, and stops at `<EOS>`. The two RNNs have separate parameters and are trained jointly on the same loss:

`L = -(1/N) Σ_n Σ_t log p(y_t^(n) | y_<t^(n), x^(n))`.

There are two slightly different ways to wire `c` in, and both appear in the 2014 papers:

- **Sutskever et al.:** `c` initializes the decoder's hidden state, and the decoder then runs as an ordinary language model. They used two separate 4-layer LSTMs, because a deep encoder and a deep decoder were both better than one shared shallow network.
- **Cho et al.:** every decoder step is conditioned on `c` (and on the previous word), so the context stays visible for the whole generation. Their decoder is a GRU, the gated unit they introduced in the same paper: a reset gate and an update gate, no separate memory cell.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two ways to wire the context into the decoder. Top, Sutskever: the context c initializes h0, and the decoder then runs h0 to h1 to h2 without seeing c again. Bottom, Cho: c is an input at every step, feeding h0, h1 and h2.">
<defs><marker id="r223b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Sutskever: c is the initial state</text>
<rect class="bxa" x="20" y="40" width="70" height="30" rx="4"/><text x="55" y="59" text-anchor="middle">c</text>
<path class="la" d="M90,55 H108" marker-end="url(#r223b)"/>
<rect class="bx" x="110" y="40" width="64" height="30" rx="4"/><text x="142" y="59" text-anchor="middle">h_0</text>
<path class="ln" d="M174,55 H196" marker-end="url(#r223b)"/>
<rect class="bx" x="198" y="40" width="64" height="30" rx="4"/><text x="230" y="59" text-anchor="middle">h_1</text>
<path class="ln" d="M262,55 H284" marker-end="url(#r223b)"/>
<rect class="bx" x="286" y="40" width="64" height="30" rx="4"/><text x="318" y="59" text-anchor="middle">h_2</text>
<text class="s m" x="370" y="59">no c after h_0</text>
<line class="gr" x1="20" y1="95" x2="460" y2="95"/>
<text class="h" x="20" y="122">Cho: c is an input at every step</text>
<rect class="bx" x="110" y="145" width="64" height="30" rx="4"/><text x="142" y="164" text-anchor="middle">h_0</text>
<rect class="bx" x="230" y="145" width="64" height="30" rx="4"/><text x="262" y="164" text-anchor="middle">h_1</text>
<rect class="bx" x="350" y="145" width="64" height="30" rx="4"/><text x="382" y="164" text-anchor="middle">h_2</text>
<path class="ln" d="M174,160 H228" marker-end="url(#r223b)"/>
<path class="ln" d="M294,160 H348" marker-end="url(#r223b)"/>
<rect class="bxa" x="20" y="215" width="70" height="30" rx="4"/><text x="55" y="234" text-anchor="middle">c</text>
<path class="ln" d="M55,215 V200 H382"/>
<path class="ln" d="M142,200 V177" marker-end="url(#r223b)"/>
<path class="ln" d="M262,200 V177" marker-end="url(#r223b)"/>
<path class="ln" d="M382,200 V177" marker-end="url(#r223b)"/>
<text class="s m" x="20" y="260">c is concatenated with the input at every step</text>
</svg>
<figcaption>Sutskever passes the context once, as the decoder's first state; Cho feeds it at every step.</figcaption>
</figure>

The PyTorch shapes are worth knowing cold, because most seq2seq bugs are shape bugs:

| object | shape |
|---|---|
| `src` token ids | `(B, T_x)` |
| `src` embeddings | `(B, T_x, E)` |
| encoder outputs (all steps) | `(B, T_x, H)` |
| encoder final `h`, `c` (LSTM) | `(L, B, H)` |
| decoder input ids | `(B, T_y)` |
| decoder outputs | `(B, T_y, H)` |
| logits per step | `(B, T_y, V)` |

`L` is the number of layers and `V` the target vocabulary. With `batch_first=True` the batch dimension comes first for inputs and outputs; the hidden state always keeps layers first. The decoder's initial state is the encoder's final state, which is why the two RNNs must agree on `H`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One decoder step: the previous token is embedded, concatenated with the context, fed to the LSTM with its state, projected to vocabulary logits and normalized with softmax. Shapes: token (B,), embedding (B, E), context (B, H), concatenation (B, E+H), state (B, H), logits (B, V), probabilities (B, V).">
<defs><marker id="r223a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">One decoder step, with shapes</text>
<rect class="bxa" x="30" y="36" width="150" height="28" rx="4"/><text x="105" y="55" text-anchor="middle">y_{t−1} (B,)</text>
<path class="ln" d="M105,64 V82" marker-end="url(#r223a)"/>
<rect class="bx" x="30" y="84" width="150" height="28" rx="4"/><text x="105" y="103" text-anchor="middle">embed → (B, E)</text>
<rect class="bx" x="210" y="84" width="140" height="28" rx="4"/><text x="280" y="103" text-anchor="middle">context c (B, H)</text>
<path class="ln" d="M105,112 V130" marker-end="url(#r223a)"/>
<path class="ln" d="M280,112 V130" marker-end="url(#r223a)"/>
<rect class="bxa" x="30" y="132" width="310" height="28" rx="4"/><text x="185" y="151" text-anchor="middle">[embedding; c] → (B, E+H)</text>
<rect class="bx" x="356" y="132" width="104" height="28" rx="4"/><text x="408" y="151" text-anchor="middle">state (h, c)</text>
<path class="ln" d="M185,160 V178" marker-end="url(#r223a)"/>
<path class="ln" d="M408,160 V170 H345 V178" marker-end="url(#r223a)"/>
<rect class="bxa" x="30" y="180" width="330" height="28" rx="4"/><text x="195" y="199" text-anchor="middle">LSTM → s_t (B, H)</text>
<path class="ln" d="M195,208 V226" marker-end="url(#r223a)"/>
<rect class="bx" x="30" y="228" width="190" height="28" rx="4"/><text x="125" y="247" text-anchor="middle">W_o → logits (B, V)</text>
<path class="ln" d="M220,242 H228" marker-end="url(#r223a)"/>
<rect class="bxo" x="230" y="228" width="180" height="28" rx="4"/><text x="320" y="247" text-anchor="middle">softmax → p_t (B, V)</text>
<text class="s m" x="20" y="284">same weights every step; only the inputs change</text>
</svg>
<figcaption>One decoder step: embed the previous word, combine it with the context, run the LSTM, project to the vocabulary and normalize.</figcaption>
</figure>

A minimal pair of modules:

```python
import torch, torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.LSTM(emb, hid, batch_first=True)
    def forward(self, src):
        out, (h, c) = self.rnn(self.emb(src))
        return out, h, c          # out: (B, T_x, H); h, c: (1, B, H)

class Decoder(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.LSTM(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, vocab)
    def forward(self, tgt_in, h, c):
        out, (h, c) = self.rnn(self.emb(tgt_in), (h, c))
        return self.out(out), h, c # logits: (B, T_y, V)
```

The first papers were tiny by modern standards but already large for their time. Cho et al. used 1,000 hidden units, 500-dimensional word embeddings and a 1,000-dimensional context, trained on phrase pairs from a 348M-word corpus. Sutskever et al. used 4 LSTM layers with 1,000 cells each, 1,000-dimensional embeddings, a 160k-word source vocabulary, an 80k-word target vocabulary and 384M parameters (64M of them recurrent). Their state carries 8,000 numbers: 4 layers × 1,000 cells × a hidden and a cell vector.

The first results were not pure neural translation:

| system | WMT'14 En→Fr test BLEU |
|---|---:|
| phrase-based SMT baseline (Moses / Schwenk) | 33.30 |
| Cho et al. 2014: SMT + RNN Encoder-Decoder phrase score | 33.87 |
| Cho et al. 2014: + continuous-space LM | 34.64 |
| Sutskever et al. 2014: single reversed LSTM, beam 12 | 30.59 |
| Sutskever et al. 2014: 5-LSTM ensemble, beam 2 | 34.50 |
| Sutskever et al. 2014: 5-LSTM ensemble, beam 12 | 34.81 |
| Sutskever et al. 2014: rescoring SMT 1000-best | 36.5 |

(BLEU is a corpus-level n-gram precision score with a brevity penalty; higher is better, and it is not a perfect proxy for translation quality.)

Cho et al. used the encoder-decoder as an extra phrase-pair feature inside Moses, not as a standalone translator. Sutskever et al. were the first to beat the SMT baseline with a pure neural system on a large translation task. Two engineering details mattered a lot: they reversed the source sentence (so the first source word is close to the first target word and the optimization path is shorter), and they found that beam size 1 already worked while beam size 2 gave most of the benefit of a wider beam.

The reversal result is a good clue to what comes next: perplexity fell from 5.8 to 4.7 and BLEU rose from 25.9 to 30.6 just by changing the order of the input. The model was not short of parameters. It was short of an easy path from the input to the output.

## The Sticky-Note Bottleneck

The context vector has a fixed size `H` no matter how long the input is. That is the whole design: `c` is the only channel between the encoder and the decoder. For a 3-word instruction, 1,000 numbers are plenty. For a 50-word recipe, the same 1,000 numbers must carry ingredients, quantities, verbs, negation, clause structure and order. For a 200-word paragraph, more still. Something has to be dropped.

This is not a data problem or a training bug; it is a capacity argument. Any fixed-length code of a variable-length input is lossy once the input carries more information than the code can represent. The encoder is a learned compressor, and the decoder gets only the compressed version. Think of a fixed-size sticky note: the encoder may write anything it likes, but the note never gets bigger.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Inputs of 3, 50 and 200 words, drawn as bars of increasing length, all converge on one context box of fixed size H. The longest input has the most information to lose.">
<defs><marker id="r223c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">The context is the only bridge</text>
<text class="s" x="20" y="55">3 words</text>
<rect class="bxo" x="90" y="42" width="10" height="18"/>
<text class="s" x="20" y="100">50 words</text>
<rect class="bx" x="90" y="87" width="100" height="18"/>
<text class="s" x="20" y="145">200 words</text>
<rect class="bxw" x="90" y="132" width="260" height="18"/>
<path class="ln" d="M100,51 L368,86" marker-end="url(#r223c)"/>
<path class="ln" d="M190,96 H368" marker-end="url(#r223c)"/>
<path class="ln" d="M350,141 L368,112" marker-end="url(#r223c)"/>
<rect class="bxa" x="370" y="70" width="90" height="50" rx="5"/>
<text x="415" y="91" text-anchor="middle">context</text>
<text class="s" x="415" y="109" text-anchor="middle">H numbers</text>
<text class="s m" x="20" y="180">H is fixed: 256 (toy), 1,000 (Cho), 8,000 (Sutskever).</text>
<text class="s wa" x="20" y="198">the longest input has the most to lose</text>
</svg>
<figcaption>Every input length leaves through the same fixed-size box, so the longest sentences lose the most detail.</figcaption>
</figure>

The empirical evidence was immediate. Cho et al. (2014b) showed that translation quality deteriorates rapidly as input sentences get longer. Bahdanau et al. reproduced it: in their length plot, the vanilla RNN Encoder-Decoder's BLEU falls sharply as sentences grow, while the attention model stays roughly flat. Their test-set table makes the same point:

| model | all sentences | sentences with no unknown words |
|---|---:|---:|
| RNNencdec-30 (vanilla, trained ≤ 30 words) | 13.93 | 24.19 |
| RNNencdec-50 (vanilla, trained ≤ 50 words) | 17.82 | 26.71 |
| RNNsearch-50 (attention) | 26.75 | 34.16 |
| Moses | 33.30 | 35.63 |

The vanilla model gains only about 4 BLEU on all sentences from seeing longer training sentences, and it is far behind the phrase-based system. Attention (the next topic) gains about 9 BLEU over the vanilla model with the same data, and nearly catches Moses on known words.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Sketch of BLEU against sentence length. The vanilla encoder-decoder curve falls steadily as sentences get longer; the attention curve stays almost flat. Axes are qualitative, with length ticks at 10 to 50 words.">
<text class="h" x="20" y="20">BLEU against sentence length (sketch)</text>
<path class="ln" d="M60,200 H440"/>
<path class="ln" d="M60,200 V40"/>
<text class="s m" x="440" y="240" text-anchor="end">sentence length</text>
<text class="s m" x="48" y="46" text-anchor="end">BLEU</text>
<text class="s m" x="100" y="220" text-anchor="middle">10</text>
<text class="s m" x="160" y="220" text-anchor="middle">20</text>
<text class="s m" x="220" y="220" text-anchor="middle">30</text>
<text class="s m" x="280" y="220" text-anchor="middle">40</text>
<text class="s m" x="340" y="220" text-anchor="middle">50</text>
<path class="ln" d="M100,200 V206 M160,200 V206 M220,200 V206 M280,200 V206 M340,200 V206"/>
<path class="lw" d="M100,60 C140,62 150,92 180,108 S240,152 300,172 S340,188 360,192"/>
<path class="lo" d="M100,60 C160,62 240,66 320,70 S350,72 360,74"/>
<text class="s wa" x="300" y="150" text-anchor="end">vanilla</text>
<text class="s ok" x="300" y="52" text-anchor="end">with attention</text>
<text class="s m" x="20" y="262">schematic, after Bahdanau et al. 2015, Fig. 2</text>
</svg>
<figcaption>The vanilla model's BLEU drops as sentences grow; attention keeps it roughly flat. The axes are qualitative, not measured points.</figcaption>
</figure>

Sutskever et al.'s reversal trick is a workaround for the same bottleneck: putting corresponding words near each other shortens the path the gradient has to travel, so the fixed vector is used more effectively. It helps, but it does not give the decoder a second look at the source. That is exactly what attention does.

## Training the Decoder: Teacher Forcing

During training we know the correct target sentence, so at step `t` we can feed the decoder the true `y_{t-1}` instead of its own previous guess. This is **teacher forcing**. It has two big advantages:

1. **No error cascade.** Early in training the model's guesses are bad; feeding them back means step 2 is conditioned on garbage from step 1, step 3 on worse, and learning is slow and unstable.
2. **Parallelism.** With the whole target known, the decoder can run over all `T_y` steps in one pass: the input is just the target shifted right by one, starting with `<SOS>`. No Python loop over time is needed for a vanilla RNN.

The loss is per-token cross-entropy, summed (or averaged) over the target sequence, with padding positions ignored:

```python
tgt_in  = tgt[:, :-1]                 # <SOS> ... y_{T-1}
tgt_out = tgt[:, 1:]                  # y_1 ... <EOS>
logits, _, _ = model(src, tgt_in)      # (B, T_y, V)
loss = F.cross_entropy(logits.reshape(-1, V), tgt_out.reshape(-1),
                      ignore_index=PAD)
```

The catch is **exposure bias**: during training the decoder always sees a perfect prefix, but at inference it sees its own, possibly wrong, prefix. A model that has never practiced recovering from a mistake can derail after the first one, and the effect compounds over long outputs. This is the train/test mismatch that later work tried to remove.

**Scheduled sampling** (Bengio et al., 2015) is the best-known fix. At each step, flip a coin: with probability `ε` feed the ground-truth token, otherwise feed the model's own prediction. Start with `ε = 1` (pure teacher forcing) and decay it during training, so the model gradually practices on its own output. The schedule is a hyperparameter; the paper explores linear and inverse-sigmoid decays. Later approaches optimized sequence-level objectives directly (REINFORCE, minimum risk training), attacking the same mismatch from the other side.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top, training with teacher forcing: every step receives the true previous word, so all steps are correct. Bottom, inference: step 1 predicts onions wrongly, and that wrong word is fed to step 2, whose wrong output is fed to step 3, so the error compounds.">
<defs><marker id="r223e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r223e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Training: feed the true previous word</text>
<rect class="bx" x="70" y="40" width="90" height="44" rx="4"/><text class="s" x="115" y="58" text-anchor="middle">step 1</text><text class="s ok" x="115" y="76" text-anchor="middle">chop</text>
<rect class="bx" x="200" y="40" width="90" height="44" rx="4"/><text class="s" x="245" y="58" text-anchor="middle">step 2</text><text class="s ok" x="245" y="76" text-anchor="middle">the</text>
<rect class="bx" x="330" y="40" width="90" height="44" rx="4"/><text class="s" x="375" y="58" text-anchor="middle">step 3</text><text class="s ok" x="375" y="76" text-anchor="middle">onions</text>
<path class="ln" d="M115,120 V86" marker-end="url(#r223e)"/>
<path class="ln" d="M245,120 V86" marker-end="url(#r223e)"/>
<path class="ln" d="M375,120 V86" marker-end="url(#r223e)"/>
<text class="s" x="115" y="136" text-anchor="middle">&lt;SOS&gt;</text>
<text class="s ok" x="245" y="136" text-anchor="middle">chop ✓</text>
<text class="s ok" x="375" y="136" text-anchor="middle">the ✓</text>
<line class="gr" x1="20" y1="155" x2="460" y2="155"/>
<text class="h" x="20" y="180">Inference: feed its own guess</text>
<rect class="bx" x="70" y="200" width="90" height="44" rx="4"/><text class="s" x="115" y="218" text-anchor="middle">step 1</text><text class="s wa" x="115" y="236" text-anchor="middle">onions ✗</text>
<rect class="bx" x="200" y="200" width="90" height="44" rx="4"/><text class="s" x="245" y="218" text-anchor="middle">step 2</text><text class="s wa" x="245" y="236" text-anchor="middle">wrong ✗</text>
<rect class="bx" x="330" y="200" width="90" height="44" rx="4"/><text class="s" x="375" y="218" text-anchor="middle">step 3</text><text class="s wa" x="375" y="236" text-anchor="middle">wrong ✗</text>
<path class="ln" d="M115,264 V246" marker-end="url(#r223e)"/>
<path class="lw" d="M245,264 V246" marker-end="url(#r223e2)"/>
<path class="lw" d="M375,264 V246" marker-end="url(#r223e2)"/>
<text class="s" x="115" y="280" text-anchor="middle">&lt;SOS&gt;</text>
<text class="s wa" x="245" y="280" text-anchor="middle">onions</text>
<text class="s wa" x="375" y="280" text-anchor="middle">wrong</text>
<text class="s m" x="240" y="296" text-anchor="middle">one error is fed back and compounds: exposure bias</text>
</svg>
<figcaption>Teacher forcing keeps every training step on the true prefix; at inference the model's own wrong words are fed back and the error compounds.</figcaption>
</figure>

Teacher forcing is still the default for RNN seq2seq training. It is simple, stable, and fully parallel over time; scheduled sampling is a patch on top, not a replacement.

## Choosing Words at Inference: Beam Search and Friends

At inference there is no target sentence to copy. The decoder gives a distribution over the vocabulary at each step, and something has to pick a token.

**Greedy decoding** takes the argmax at every step. It is fast (one forward pass per token, no branching) but myopic: a word that looks best now can lead to a dead end two steps later. If the model is 60% on "chop" and 40% on "cook", greedy commits to "chop" and never explores the "cook" continuation.

**Beam search** keeps the `k` best partial hypotheses alive. Each step it expands every live prefix with every vocabulary word, scores the extensions by cumulative log-probability, and keeps the top `k`. A hypothesis that emits `<EOS>` moves to the finished set. The score is a sum, which is the log of the product:

`score(y_1 … y_t) = Σ_{i=1..t} log p(y_i | y_<i, x)`.

Sums of negative numbers favor short outputs, so practical beam search normalizes by length. GNMT (Wu et al., 2016) used

`lp(Y) = (5 + |Y|)^α / (5 + 1)^α`, with `α` around 0.6-0.7,

and added a coverage penalty `β Σ_i log(min(Σ_j p_{i,j}, 1))` so that the beam does not leave source words untranslated. The final score is `log P(Y|X) / lp(Y) + cp(X;Y)`. With `α = β = 0` this reduces to plain beam search.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Beam search with width 2. From SOS, chop scores minus 0.51 and cook minus 1.20. The next step gives chop the minus 0.73, chop a minus 2.81 and cook the minus 1.56. The two best prefixes are kept and chop a is pruned.">
<defs><marker id="r223f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Beam search, k = 2</text>
<rect class="bx" x="20" y="110" width="70" height="30" rx="4"/><text x="55" y="129" text-anchor="middle">&lt;SOS&gt;</text>
<rect class="bxa" x="120" y="45" width="100" height="30" rx="4"/><text class="s" x="170" y="64" text-anchor="middle">chop −0.51</text>
<rect class="bxa" x="120" y="165" width="100" height="30" rx="4"/><text class="s" x="170" y="184" text-anchor="middle">cook −1.20</text>
<path class="ln" d="M90,120 L118,64" marker-end="url(#r223f)"/>
<path class="ln" d="M90,130 L118,176" marker-end="url(#r223f)"/>
<rect class="bxo" x="270" y="20" width="180" height="28" rx="4"/><text class="s" x="360" y="39" text-anchor="middle">chop the −0.73</text>
<rect class="bx dash" x="270" y="78" width="180" height="28" rx="4"/><text class="s m" x="360" y="97" text-anchor="middle">chop a −2.81</text>
<rect class="bxo" x="270" y="160" width="180" height="28" rx="4"/><text class="s" x="360" y="179" text-anchor="middle">cook the −1.56</text>
<path class="lo" d="M220,55 L268,36" marker-end="url(#r223f)"/>
<path class="ln dash" d="M220,65 L268,90" marker-end="url(#r223f)"/>
<path class="lo" d="M220,180 H268" marker-end="url(#r223f)"/>
<text class="s wa" x="360" y="122" text-anchor="middle">pruned: not in the top 2</text>
<text class="s m" x="20" y="230">scores are log p: a product of probabilities becomes a sum</text>
<text class="s m" x="20" y="250">divide by a length penalty or short outputs win</text>
</svg>
<figcaption>Each step expands every live prefix, scores the extensions by summed log-probability and keeps the best k; the rest are pruned.</figcaption>
</figure>

Beam width is a compute/quality knob. Sutskever et al. saw beam 2 capture most of the gain over greedy; GNMT kept 8-12 hypotheses. Wider beams are slower (each step costs `k × V` scores) and tend to produce safe, repetitive text. Beam search is still a heuristic: it can prune a prefix that would have led to the best full sentence.

For open-ended generation, sampling is usually better than beam search:

- **Temperature** divides the logits by `T` before softmax. `T < 1` sharpens the distribution (more confident, more repetitive); `T > 1` flattens it (more surprising, more errors); `T = 1` leaves the model as trained.
- **Top-k sampling** keeps the `k` most likely tokens, renormalizes, and samples. `k` is fixed, so it can be too narrow when the model is uncertain and too wide when it is confident.
- **Nucleus (top-p) sampling** keeps the smallest set of tokens whose cumulative probability reaches `p` (typically 0.9-0.95), renormalizes, and samples. The candidate set adapts: narrow when the model is confident, wide when it is unsure.

The rule of thumb: translation, captioning and other tasks with a single right answer use beam search; stories, dialogue and anything where diversity is the point use sampling with temperature, top-k or top-p. All of these strategies sit *after* the model's probabilities; none of them fixes a bad model, and none of them fixes the bottleneck.

## Timeline

| year | step |
|---|---|
| 2014 | Cho et al.: RNN Encoder-Decoder with GRU, used as an SMT feature; Sutskever et al.: end-to-end LSTM seq2seq |
| 2015 | Bahdanau et al.: attention; Luong et al.: dot/general/concat scoring; Bengio et al.: scheduled sampling |
| 2016 | GNMT: deep encoder-decoder, beam search with length and coverage penalties |
| 2017 | Transformer: attention only, no recurrence |

## The single fact

**An encoder-decoder RNN maps a variable-length input to a variable-length output by squeezing the input into one fixed-size context vector and generating the output from it one token at a time; teacher forcing trains the decoder on true prefixes, and beam search or sampling chooses tokens at inference. The fixed-size vector is the design's ceiling: quality falls as inputs get longer, which is why attention came next.**

## What is still missing

- Exact per-length BLEU numbers from Bahdanau et al. Fig. 2 (the plot is a sketch in this report; the table numbers are exact).
- The full training recipes (optimizer, batch sizes, regularization) of the 2014 papers.
- Attention mechanics: the next topic, "The attention lineage: Bahdanau → Luong → self-attention".
- Other seq2seq tasks (summarization, dialogue, parsing) and the later convolutional and Transformer replacements.

## References

- Cho et al., *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation*, EMNLP 2014, arXiv:1406.1078.
- Cho et al., *On the Properties of Neural Machine Translation: Encoder-Decoder Approaches*, SSST-8 2014, arXiv:1409.1259.
- Sutskever, Vinyals, Le, *Sequence to Sequence Learning with Neural Networks*, NeurIPS 2014, arXiv:1409.3215.
- Bahdanau, Cho, Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*, ICLR 2015, arXiv:1409.0473.
- Luong, Pham, Manning, *Effective Approaches to Attention-based Neural Machine Translation*, EMNLP 2015, arXiv:1508.04025.
- Bengio et al., *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks*, NeurIPS 2015, arXiv:1506.03099.
- Wu et al., *Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation*, 2016, arXiv:1609.08144.
- Fan, Lewis, Dauphin, *Hierarchical Neural Story Generation*, ACL 2018, arXiv:1805.04833 (top-k sampling).
- Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020, arXiv:1904.09751 (nucleus sampling).
- Papineni et al., *BLEU: a Method for Automatic Evaluation of Machine Translation*, ACL 2002, https://aclanthology.org/P02-1040/.
- PyTorch LSTM documentation, https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html.
