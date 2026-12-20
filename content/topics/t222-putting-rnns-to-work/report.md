# 222 — Putting RNNs to work

**Part:** 06 Sequence Models & Transformers > Recurrent Models: Memory Through Time > Putting RNNs to work
**Status:** done
**Started:** 2026-12-21
**Method:** primary papers + framework docs + the section long read, cross-checked

## The idea

A recurrent cell is one step: `h_t = f(x_t, h_{t-1})`. "Putting RNNs to work" is choosing the wiring around that step, and two questions decide almost everything.

1. **Direction.** May position `t` see positions after `t`? If the whole input is available (tagging, classification, the encoder half of a translation model), read it both ways: a **bidirectional** RNN. If the model must produce the future one token at a time (language modelling, decoding), it may only read backwards from the present: a **causal** RNN.
2. **Shape.** What comes out? One label for the whole sequence (**sequence classification**), one token per step (**generation** or sequence labelling), or a whole new sequence decoded from an encoder's summary (**encoder-decoder**).

Karpathy's RNN post draws the same taxonomy as five pictures: fixed→fixed (vanilla), fixed→sequence (image captioning), sequence→fixed (sentiment), sequence→sequence (machine translation), and synced sequence→sequence (video frame labelling) ([karpathy.github.io](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)). Every "RNN application" below is one of those five.

The last section is the bill: whatever the shape, the chain `h_t ← h_{t-1}` has depth `T`, so it cannot be parallelized over time. That is the **sequential bottleneck**, and it is why attention and then Transformers replaced recurrence.

## 1. Bidirectional RNNs

A left-to-right RNN at position `t` has seen `x_1..x_t` only. For labelling a sequence that is already fully available, the words after `t` are just as informative: in "the river bank was steep", *bank* is settled by *river*, which comes before, and in "I deposited money at the bank", by *deposited*. A fixed look-ahead window is a compromise; a second recurrence running the other way is the clean answer.

Schuster and Paliwal introduced the **bidirectional RNN (BRNN)** in 1997: two separate RNNs, one starting at `x_1` and going forward, one starting at `x_T` and going backwards, both connected to the same output layer. Their point is that the network can be trained "without the limitation of using input information just up to a preset future frame", because it is trained simultaneously in the positive and negative time direction ([IEEE TSP 45(11):2673–2681](https://www.twosigma.com/articles/bidirectional-recurrent-neural-networks)). The equations are two recurrences plus an output:

```text
→h_t = f(W_x→ x_t + W_→→ →h_{t-1} + b→)      t = 1 … T
←h_t = f(W_x← x_t + W_←← ←h_{t+1} + b←)      t = T … 1
y_t  = g(W_y [→h_t ; ←h_t] + b_y)
```

Things that matter in practice:

- **The directions never talk to each other inside a layer.** Each has its own weights, its own hidden state, and (for LSTM) its own cell state. They only meet in the output layer (or in the next layer's input).
- **Cost is 2×.** Two sets of parameters and two passes, so a bidirectional layer has twice the parameters and twice the compute of a unidirectional layer of the same hidden size. The two passes are independent, so they can run in parallel within a layer ([D2L 10.4](https://d2l.ai/chapter_recurrent-modern/bi-rnn.html)).
- **The output width doubles.** If each direction is `H`, the per-position representation is `[→h_t ; ←h_t]`, size `2H`. In PyTorch `nn.LSTM(hidden_size=256, bidirectional=True)` returns per-step outputs of width 512 ([PyTorch LSTM docs](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)).
- **The backward pass is just a forward pass over the reversed input.** Implementations reverse the sequence, run an ordinary cell, then flip the states back to the original index order. That is why *any* cell (vanilla, LSTM, GRU) becomes bidirectional for free: bidirectionality wraps the time axis, it is not a property of the cell.
- **The whole sequence must exist before any output does.** The backward state at `t` needs `x_T`. So a bidirectional layer cannot stream, and cannot be used in an autoregressive decoder: the backward half would see the token it is supposed to predict. It belongs in encoders, taggers and classifiers ([deeplearningnotes.com](https://deeplearningnotes.com/rnns-attention/advanced-rnns/bidirectional-rnns)).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A forward LSTM reads x1 to x4 left to right and a backward LSTM reads x4 to x1. At each position the two 256-number states are concatenated into 512 numbers. For a sequence summary, concatenate the forward state at x4 with the backward state at x1.">
<defs><marker id="t222r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t222r1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One layer, two directions</text>
<rect class="bxa" x="20" y="44" width="54" height="30" rx="5"/><text x="47" y="64" text-anchor="middle">→h₁</text>
<rect class="bxa" x="100" y="44" width="54" height="30" rx="5"/><text x="127" y="64" text-anchor="middle">→h₂</text>
<rect class="bxa" x="180" y="44" width="54" height="30" rx="5"/><text x="207" y="64" text-anchor="middle">→h₃</text>
<rect class="bxa" x="260" y="44" width="54" height="30" rx="5"/><text x="287" y="64" text-anchor="middle">→h₄</text>
<path class="la" d="M74,59 H100" marker-end="url(#t222r1b)"/><path class="la" d="M154,59 H180" marker-end="url(#t222r1b)"/><path class="la" d="M234,59 H260" marker-end="url(#t222r1b)"/>
<rect class="bx" x="29" y="107" width="36" height="28" rx="4"/><text x="47" y="126" text-anchor="middle">x₁</text>
<rect class="bx" x="109" y="107" width="36" height="28" rx="4"/><text x="127" y="126" text-anchor="middle">x₂</text>
<rect class="bx" x="189" y="107" width="36" height="28" rx="4"/><text x="207" y="126" text-anchor="middle">x₃</text>
<rect class="bx" x="269" y="107" width="36" height="28" rx="4"/><text x="287" y="126" text-anchor="middle">x₄</text>
<path class="ln" d="M47,107 V76" marker-end="url(#t222r1a)"/><path class="ln" d="M127,107 V76" marker-end="url(#t222r1a)"/><path class="ln" d="M207,107 V76" marker-end="url(#t222r1a)"/><path class="ln" d="M287,107 V76" marker-end="url(#t222r1a)"/>
<path class="ln" d="M47,135 V168" marker-end="url(#t222r1a)"/><path class="ln" d="M127,135 V168" marker-end="url(#t222r1a)"/><path class="ln" d="M207,135 V168" marker-end="url(#t222r1a)"/><path class="ln" d="M287,135 V168" marker-end="url(#t222r1a)"/>
<rect class="bx" x="20" y="170" width="54" height="30" rx="5"/><text x="47" y="190" text-anchor="middle">←h₁</text>
<rect class="bx" x="100" y="170" width="54" height="30" rx="5"/><text x="127" y="190" text-anchor="middle">←h₂</text>
<rect class="bx" x="180" y="170" width="54" height="30" rx="5"/><text x="207" y="190" text-anchor="middle">←h₃</text>
<rect class="bx" x="260" y="170" width="54" height="30" rx="5"/><text x="287" y="190" text-anchor="middle">←h₄</text>
<path class="ln" d="M260,185 H234" marker-end="url(#t222r1a)"/><path class="ln" d="M180,185 H154" marker-end="url(#t222r1a)"/><path class="ln" d="M100,185 H74" marker-end="url(#t222r1a)"/>
<text class="s" x="336" y="60">at each t:</text>
<text class="s mono" x="336" y="82">[→h_t ; ←h_t]</text>
<text class="s m" x="336" y="102">256 + 256 = 512</text>
<text class="s" x="336" y="138">summary:</text>
<text class="s mono" x="336" y="158">→h_T at x₄</text>
<text class="s mono" x="336" y="178">←h₁ at x₁</text>
<text class="s mono ac" x="336" y="198">concat → 512</text>
<text class="s m" x="20" y="232">the backward pass starts at x₄: no streaming, no generation</text>
</svg>
<figcaption>The two directions have separate weights and never exchange state; their per-position outputs are concatenated, and a sequence summary joins the forward state at the last token with the backward state at the first.</figcaption>
</figure>

## 2. Bidirectional LSTMs

A **bidirectional LSTM (BLSTM/BiLSTM)** is the same wrapper around LSTM cells: one LSTM reads left to right with `(→h, →c)`, another right to left with `(←h, ←c)`, and the outputs are concatenated. Graves and Schmidhuber (2005) were the first to apply bidirectional training to LSTM, and also derived a full-gradient version of the LSTM learning algorithm. On TIMIT framewise phoneme classification their IJCNN paper reports test accuracy of **69.5% for bidirectional LSTM**, against 65.5% for unidirectional LSTM, 64.7% for a bidirectional vanilla RNN and 64.5% for a vanilla RNN ([PDF](https://sferics.idsia.ch/pub/juergen/ijcnn2005.pdf); journal version [Neural Networks 18(5–6):602–610](https://pubmed.ncbi.nlm.nih.gov/16112549)). Bidirectional training helped LSTM more than it helped a plain RNN, which the authors put down to the plain RNN's shorter effective memory: it cannot exploit the extra future context.

The canonical NLP use is **BiLSTM-CRF** for sequence tagging. Huang, Xu and Yu (2015) put a CRF layer over a BiLSTM's per-token scores: the BiLSTM supplies past and future context, the CRF supplies sentence-level tag consistency (a valid BIO sequence, for example). Their CoNLL 2003 named-entity result is **90.10 F1 with Senna embeddings and gazetteer features**, and **84.26 F1 with randomly initialized embeddings**; POS tagging reaches 97.55% ([arXiv:1508.01991](https://arxiv.org/abs/1508.01991)). The same recipe (BiLSTM + character CNN + CRF) is what Lample et al. (2016) used to reach state of the art at the time.

Framework details that cause real bugs:

- **Shapes.** For `nn.LSTM(input, hidden, num_layers=L, bidirectional=True, batch_first=True)`: `output` is `(B, T, 2H)` (top layer only, forward and backward concatenated), while `h_n` and `c_n` are `(2L, B, H)`. `h_n[-2]` is the top layer's forward final state (at `t = T`), `h_n[-1]` is its backward final state (at `t = 1`).
- **`h_n` is not `output[:, -1]`.** The PyTorch docs say it explicitly: `output[:, -1]` holds the final *forward* state but the *initial* backward state, whereas `h_n` holds the final forward and final backward states ([docs](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)). For a classifier over the whole sequence, use `torch.cat([h_n[-2], h_n[-1]], dim=-1)` (or pool over `output`), not `output[:, -1]`.
- **Stacking.** A second BiLSTM layer receives `2H` inputs, not `H`. With `num_layers=L` PyTorch handles this internally, but a hand-written stack must remember it.
- **Packing.** For a padded batch, use `pack_padded_sequence` / `pad_packed_sequence` (or a mask) so the recurrence never runs over padding; otherwise the "last" state is the state after the pad tokens ([PyTorch docs](https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html)).
- **Not in a decoder.** A BiLSTM needs the whole sequence, so it is fine for the encoder and for tagging, and wrong for autoregressive generation.

## 3. Sequence classification

**Many-to-one.** Run the RNN over the whole sequence, take one summary vector, pass it through a linear layer and a softmax, and train with cross-entropy. This is Karpathy's `sequence → fixed` mode (sentiment analysis is his example) and the standard IMDB movie-review setup: 25,000 labelled reviews for training and 25,000 for testing, binary positive/negative ([Keras IMDB example](https://keras.io/examples/nlp/bidirectional_lstm_imdb/)).

The design question is the **summary**. Options, in increasing order of how much of the sequence they keep:

- **Last hidden state.** `h_T` for a unidirectional RNN; for a bidirectional one, `[→h_T ; ←h_1]` as above. Cheap, but it forces everything into one vector.
- **Mean or max pooling over time** (masked so padding is excluded). Often stronger for long inputs, because every token contributes.
- **Attention pooling**: learn a score per token, take the weighted sum. This is attention as a classifier, not as a decoder.
- **All states → another layer** (a second RNN, a CNN, or a CRF) when the task is sequence *labelling* rather than sequence classification.

Two distinctions worth keeping straight:

- **Classification vs labelling.** Classification returns one label per sequence (sentiment, topic, spam). Labelling returns one label per token (POS, NER, chunking) and is the task that wants a BiLSTM + CRF, because neighbouring tags constrain each other.
- **Bidirectional is free here.** The whole input is available at prediction time, so there is no causality constraint. That is exactly why sentiment, NER, POS and the encoder half of MT are the natural homes for bidirectional models.

Padding is the classic silent bug: if you take `output[:, -1]` from a padded batch you get the state after the pad tokens, not after the last real word. Mask or pack first, then take the summary.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A padded batch of tokens goes into a bidirectional LSTM. The per-step outputs can be summarized by the last state, mean pooling or max pooling. The summary feeds a linear classifier and a softmax over C classes. Mask or pack the padding before taking the last state.">
<defs><marker id="t222r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="38" height="24" rx="3"/><text class="s" x="39" y="36" text-anchor="middle">x₁</text>
<rect class="bx" x="64" y="20" width="38" height="24" rx="3"/><text class="s" x="83" y="36" text-anchor="middle">x₂</text>
<rect class="bx" x="108" y="20" width="38" height="24" rx="3"/><text class="s" x="127" y="36" text-anchor="middle">x₃</text>
<rect class="bx" x="152" y="20" width="38" height="24" rx="3"/><text class="s" x="171" y="36" text-anchor="middle">x₄</text>
<rect class="bxw" x="196" y="20" width="38" height="24" rx="3"/><text class="s" x="215" y="36" text-anchor="middle">pad</text>
<path class="ln" d="M234,32 H278" marker-end="url(#t222r2a)"/>
<rect class="bxa" x="280" y="15" width="70" height="34" rx="5"/><text x="315" y="37" text-anchor="middle">BiLSTM</text>
<path class="ln" d="M315,49 V78" marker-end="url(#t222r2a)"/>
<rect class="bx" x="250" y="80" width="130" height="30" rx="5"/><text class="s" x="315" y="99" text-anchor="middle">last | mean | max</text>
<path class="ln" d="M315,110 V138" marker-end="url(#t222r2a)"/>
<rect class="bxa" x="250" y="140" width="130" height="30" rx="5"/><text class="s" x="315" y="159" text-anchor="middle">linear → softmax</text>
<path class="ln" d="M315,170 V198" marker-end="url(#t222r2a)"/>
<rect class="bxo" x="250" y="200" width="130" height="26" rx="5"/><text class="s" x="315" y="217" text-anchor="middle">label (C classes)</text>
<text class="s m" x="20" y="96">summary: (B, 2H)</text>
<text class="s m" x="20" y="156">logits: (B, C)</text>
<text class="s m" x="20" y="240">mask or pack the padding first</text>
</svg>
<figcaption>Classification keeps one summary of the sequence: last state, pooled state or an attention-weighted state, then a linear softmax head.</figcaption>
</figure>

## 4. Sequence generation

**Many-to-many, autoregressive.** A sequence model factorizes a distribution over sequences into one next-token prediction per step:

```text
p(y_1 … y_T | x) = ∏_t p(y_t | y_1 … y_{t-1}, x)
```

At each step the RNN computes `h_t` from the previous token and `h_{t-1}`, emits a distribution over the vocabulary, a token is chosen, and that token becomes the next input. An end-of-sequence token (`<EOS>`) is part of the vocabulary, which is how the model defines a distribution over sequences of *all* lengths rather than a fixed length (Sutskever et al., 2014, §2). This is Graves' "predict one data point at a time" and Karpathy's character-level language model: the same loop generates Shakespeare, Wikipedia markdown, LaTeX and C, one character at a time ([Graves 2013, arXiv:1308.0850](https://arxiv.org/abs/1308.0850); [Karpathy 2015](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)).

**Training vs inference is the central trap.**

- At **training** time we know the true prefix, so we feed the ground-truth previous token at every step ("teacher forcing") and compute a cross-entropy loss at every step. All steps can be computed in one pass over the sequence, because the inputs do not depend on the model's outputs.
- At **inference** time there is no ground truth: the model consumes its own samples. This mismatch is **exposure bias**; once one token is wrong, the next step is conditioned on something the model never saw in training, and errors compound. Scheduled sampling (Bengio et al., 2015) is the standard band-aid: randomly replace the true token with the model's prediction during training, with a schedule that starts fully teacher-forced and anneals toward free running ([arXiv:1506.03099](https://arxiv.org/abs/1506.03099)).

**Decoding** is the other half of generation. Given the per-step distribution:

- **Greedy**: take the argmax at each step. Fast, but one bad early choice is never revisited.
- **Sampling with temperature**: divide logits by `τ` before softmax. Karpathy's observations: `τ < 1` is more confident and conservative, `τ > 1` gives diversity at the cost of mistakes, and `τ` near 0 produces the most likely text, which often degenerates into loops.
- **Beam search**: keep the `B` best partial hypotheses by cumulative log probability, expand all of them, drop the rest; finished `<EOS>` hypotheses leave the beam. `B = 1` is greedy. Sutskever et al. found beam size 1 already worked, beam 2 gave most of the benefit, and beam 12 gave their best 34.81 BLEU ([arXiv:1409.3215](https://arxiv.org/abs/1409.3215)); the Transformer used beam 4 with a length penalty of 0.6 ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)). Scores are sums of log probabilities, so longer sequences always score lower; length normalization is why beam search needs a length penalty at all ([D2L 9.7](https://d2l.djl.ai/chapter_recurrent-modern/beam-search.html)).

**Generation must be causal.** The decoder cannot be bidirectional: the backward pass would read the very token being predicted. That single constraint is why bidirectional layers live in encoders and taggers, and unidirectional ones in decoders and language models.

Two variants are worth knowing. **Conditioned generation** (image captioning, translation) is the encoder-decoder below. **Aligned generation** handles the case where the target is a sequence of labels but no per-frame alignment is known: CTC (Graves et al., 2006) emits a label or a *blank* at every frame, sums the probability of every path that collapses (merge repeats, delete blanks) to the target, and trains on that likelihood ([ICML 2006, pp. 369–376](https://dl.acm.org/doi/10.1145/1143844.1143891)). Speech recognition and handwriting recognition were the original CTC use cases.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: teacher forcing, where each cell gets the true previous token, so all steps can run at once. Bottom: free running generation, where each cell gets the model's own previous sample, so the steps must run one at a time and errors compound.">
<defs><marker id="t222r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Train: the true token goes in</text>
<rect class="bx" x="26" y="38" width="44" height="24" rx="3"/><text class="s" x="48" y="55" text-anchor="middle">y₀</text>
<rect class="bx" x="136" y="38" width="44" height="24" rx="3"/><text class="s" x="158" y="55" text-anchor="middle">y₁</text>
<rect class="bx" x="246" y="38" width="44" height="24" rx="3"/><text class="s" x="268" y="55" text-anchor="middle">y₂</text>
<rect class="bxa" x="20" y="76" width="56" height="28" rx="4"/><text class="s" x="48" y="95" text-anchor="middle">cell</text>
<rect class="bxa" x="130" y="76" width="56" height="28" rx="4"/><text class="s" x="158" y="95" text-anchor="middle">cell</text>
<rect class="bxa" x="240" y="76" width="56" height="28" rx="4"/><text class="s" x="268" y="95" text-anchor="middle">cell</text>
<rect class="bx" x="26" y="124" width="44" height="24" rx="3"/><text class="s" x="48" y="141" text-anchor="middle">ŷ₁</text>
<rect class="bx" x="136" y="124" width="44" height="24" rx="3"/><text class="s" x="158" y="141" text-anchor="middle">ŷ₂</text>
<rect class="bx" x="246" y="124" width="44" height="24" rx="3"/><text class="s" x="268" y="141" text-anchor="middle">ŷ₃</text>
<path class="ln" d="M48,62 V74" marker-end="url(#t222r3a)"/><path class="ln" d="M158,62 V74" marker-end="url(#t222r3a)"/><path class="ln" d="M268,62 V74" marker-end="url(#t222r3a)"/>
<path class="ln" d="M48,104 V122" marker-end="url(#t222r3a)"/><path class="ln" d="M158,104 V122" marker-end="url(#t222r3a)"/><path class="ln" d="M268,104 V122" marker-end="url(#t222r3a)"/>
<path class="la" d="M76,90 H128" marker-end="url(#t222r3a)"/><path class="la" d="M186,90 H238" marker-end="url(#t222r3a)"/>
<text class="s" x="320" y="80">all steps at once:</text>
<text class="s m" x="320" y="98">the inputs are known</text>
<text class="s m" x="320" y="116">loss at every step</text>
<text class="h" x="20" y="190">Generate: the model's own token goes in</text>
<rect class="bx" x="26" y="206" width="44" height="24" rx="3"/><text class="s" x="48" y="223" text-anchor="middle">y₀</text>
<rect class="bx" x="136" y="206" width="44" height="24" rx="3"/><text class="s" x="158" y="223" text-anchor="middle">ŷ₁</text>
<rect class="bx" x="246" y="206" width="44" height="24" rx="3"/><text class="s" x="268" y="223" text-anchor="middle">ŷ₂</text>
<rect class="bxa" x="20" y="244" width="56" height="28" rx="4"/><text class="s" x="48" y="263" text-anchor="middle">cell</text>
<rect class="bxa" x="130" y="244" width="56" height="28" rx="4"/><text class="s" x="158" y="263" text-anchor="middle">cell</text>
<rect class="bxa" x="240" y="244" width="56" height="28" rx="4"/><text class="s" x="268" y="263" text-anchor="middle">cell</text>
<rect class="bxw" x="26" y="292" width="44" height="24" rx="3"/><text class="s" x="48" y="309" text-anchor="middle">ŷ₁</text>
<rect class="bxw" x="136" y="292" width="44" height="24" rx="3"/><text class="s" x="158" y="309" text-anchor="middle">ŷ₂</text>
<rect class="bxw" x="246" y="292" width="44" height="24" rx="3"/><text class="s" x="268" y="309" text-anchor="middle">ŷ₃</text>
<path class="ln" d="M48,230 V242" marker-end="url(#t222r3a)"/><path class="ln" d="M158,230 V242" marker-end="url(#t222r3a)"/><path class="ln" d="M268,230 V242" marker-end="url(#t222r3a)"/>
<path class="ln" d="M48,272 V290" marker-end="url(#t222r3a)"/><path class="ln" d="M158,272 V290" marker-end="url(#t222r3a)"/><path class="ln" d="M268,272 V290" marker-end="url(#t222r3a)"/>
<path class="la" d="M76,258 H128" marker-end="url(#t222r3a)"/><path class="la" d="M186,258 H238" marker-end="url(#t222r3a)"/>
<path class="lw dash" d="M70,304 H100 V218 H134" marker-end="url(#t222r3a)"/>
<path class="lw dash" d="M180,304 H210 V218 H244" marker-end="url(#t222r3a)"/>
<text class="s" x="320" y="252">one step at a time:</text>
<text class="s m" x="320" y="270">the prefix is the model's</text>
<text class="s wa" x="320" y="288">errors compound</text>
</svg>
<figcaption>Teacher forcing feeds the true prefix, so training steps run in parallel; generation feeds back the sampled token, so decoding is sequential and early errors change everything after them.</figcaption>
</figure>

## 5. Encoder-decoder models

An **encoder-decoder** is two RNNs in series: the encoder reads the source sequence into a representation `c`, and the decoder generates the target sequence from `c`. It is the sequence→sequence shape, and it is what made neural machine translation work end to end.

Cho et al. (2014) named the RNN Encoder–Decoder and trained it jointly to maximize the conditional log-likelihood:

```text
c  = encoder(x_1 … x_T)                    # the last hidden state (or a function of it)
h'_t = f(h'_{t-1}, y_{t-1}, c)              # decoder state, conditioned on c
p(y_t | y_<t, x) = softmax(g(h'_t, y_{t-1}, c))
max_θ  (1/N) Σ_n log p_θ(y_n | x_n)
```

Sutskever, Vinyals and Le (2014) made the same idea big: 4-layer LSTM encoder and 4-layer LSTM decoder, 1000 cells per layer, 1000-dimensional embeddings, source vocabulary 160k, target 80k, so the sentence representation is 8,000 numbers, 384M parameters in total. The decoder is an LSTM language model whose initial hidden state is the encoder's final state, and the model is trained to maximize `p(y_1..y_T' | x_1..x_T) = ∏ p(y_t | v, y_<t)`. At test time they run left-to-right beam search.

The headline numbers, all on WMT'14 English→French:

| System | BLEU |
|---|---|
| Phrase-based SMT baseline | 33.30 |
| Single forward LSTM, beam 12 | 26.17 |
| Single reversed-source LSTM, beam 12 | 30.59 |
| Ensemble of 5 reversed LSTMs, beam 1 | 33.00 |
| Ensemble of 5 reversed LSTMs, beam 2 | 34.50 |
| Ensemble of 5 reversed LSTMs, beam 12 | **34.81** |
| Rescoring the SMT 1000-best with the ensemble | 36.5 |

Two findings from that paper deserve their own lines:

- **Reverse the source.** Feeding the source sentence backwards, but not the target, dropped test perplexity from **5.8 to 4.7** and lifted BLEU from **25.9 to 30.6**. Reversing creates short-term dependencies: the first source words sit next to the first target words, which shortens the "minimal time lag" the optimizer has to bridge.
- **One vector is a bottleneck.** The decoder sees the whole source only through `c`. Cho et al. (2014b) measured the consequence: BLEU falls rapidly as source sentences get longer and as unknown words increase ([W14-4012](https://aclanthology.org/W14-4012.pdf)).

That measurement is exactly what **attention** fixes. Bahdanau, Cho and Bengio (2015) kept the encoder's *sequence* of states and let the decoder build a different context vector at every step:

```text
e_tj = score(s_{t-1}, h_j)                 # how relevant is source position j to output t
α_tj = softmax_j(e_tj)                     # alignment weights sum to 1
c_t  = Σ_j α_tj h_j                       # a different c for every output step
```

The encoder in that paper is a bidirectional RNN, which is legal because it reads the source once and the decoder remains causal. The gain is largest exactly where the fixed vector hurts: on all test sentences, RNNencdec-50 scores **17.82** BLEU while RNNsearch-50 scores **26.75**; with no unknown words, **26.71** vs **34.16** ([arXiv:1409.0473](https://arxiv.org/abs/1409.0473)). Attention is the bridge from this section to the transformer: it removes the information bottleneck while keeping the sequential decoder, and the transformer then removes the recurrence.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Encoder states h1 to h4 fan into a context vector c_t, which is a weighted sum with alignment weights. c_t feeds decoder state s_t, which continues to s_t+1 and s_t+2 and emits output tokens. Without attention the decoder would only get the final encoder state h4.">
<defs><marker id="t222r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t222r4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Encoder states</text>
<text class="s m" x="118" y="22">the old model passes only h₄</text>
<rect class="bxa" x="20" y="40" width="56" height="30" rx="5"/><text x="48" y="60" text-anchor="middle">h₁</text>
<rect class="bxa" x="100" y="40" width="56" height="30" rx="5"/><text x="128" y="60" text-anchor="middle">h₂</text>
<rect class="bxa" x="180" y="40" width="56" height="30" rx="5"/><text x="208" y="60" text-anchor="middle">h₃</text>
<rect class="bxa" x="260" y="40" width="56" height="30" rx="5"/><text x="288" y="60" text-anchor="middle">h₄</text>
<path class="ln dash" d="M48,70 L256,99"/>
<path class="ln dash" d="M128,70 L256,99"/>
<path class="ln dash" d="M208,70 L256,99"/>
<path class="ln dash" d="M288,70 L256,99"/>
<rect class="bxo" x="190" y="100" width="140" height="30" rx="5"/><text class="s mono" x="260" y="120" text-anchor="middle">cₜ = Σ αₜⱼ·hⱼ</text>
<path class="la" d="M260,130 V158" marker-end="url(#t222r4b)"/>
<rect class="bxa" x="230" y="160" width="60" height="30" rx="5"/><text x="260" y="180" text-anchor="middle">sₜ</text>
<rect class="bxa" x="320" y="160" width="56" height="30" rx="5"/><text x="348" y="180" text-anchor="middle">sₜ₊₁</text>
<rect class="bxa" x="410" y="160" width="56" height="30" rx="5"/><text x="438" y="180" text-anchor="middle">sₜ₊₂</text>
<path class="la" d="M290,175 H318" marker-end="url(#t222r4b)"/><path class="la" d="M376,175 H408" marker-end="url(#t222r4b)"/>
<rect class="bx" x="236" y="220" width="48" height="26" rx="3"/><text class="s" x="260" y="237" text-anchor="middle">yₜ</text>
<rect class="bx" x="324" y="220" width="48" height="26" rx="3"/><text class="s" x="348" y="237" text-anchor="middle">yₜ₊₁</text>
<rect class="bx" x="414" y="220" width="48" height="26" rx="3"/><text class="s" x="438" y="237" text-anchor="middle">yₜ₊₂</text>
<path class="ln" d="M260,190 V218" marker-end="url(#t222r4a)"/><path class="ln" d="M348,190 V218" marker-end="url(#t222r4a)"/><path class="ln" d="M438,190 V218" marker-end="url(#t222r4a)"/>
<text class="s" x="20" y="262">attention: each decoder step gets its own weighted sum over all hⱼ</text>
<text class="s m" x="20" y="282">fixed c: one vector must hold the whole source; BLEU drops as sentences grow</text>
</svg>
<figcaption>Attention replaces the single context vector with one per decoder step, a weighted sum over every encoder state; the decoder stays causal.</figcaption>
</figure>

## 6. The sequential bottleneck

Every recurrence has the same shape: computing `h_t` requires `h_{t-1}`. Over a sequence of length `T`, that is `T` dependent operations, and no amount of GPU width can shorten the chain. A 500-token sentence is 500 matmuls in a row; each matmul uses the whole GPU for a moment and then waits. The loss of parallelism is the reason attention won, and the Transformer paper says it plainly: recurrent models' "inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples" ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)).

The same paper's Table 1 makes the trade exact:

| Layer type | Complexity per layer | Sequential operations | Maximum path length |
|---|---|---|---|
| Self-attention | O(n²·d) | **O(1)** | **O(1)** |
| Recurrent | O(n·d²) | **O(n)** | **O(n)** |
| Convolutional | O(k·n·d²) | O(1) | O(log_k n) |

The path-length column is the second half of the story: in a recurrent net, the signal between position 1 and position `T` must cross `T` steps, which is exactly the vanishing-gradient problem from the previous topic. LSTM gates make the path trainable, but they do not make it short, and they do not make it parallel.

Three families of workarounds, all pre-Transformer:

- **Convolutional recurrence.** Quasi-RNNs alternate convolution layers, which are parallel over time, with a minimalist pooling function that is parallel over channels; the paper reports up to **16× faster** training and test than stacked LSTMs at the same hidden size ([Bradbury et al., 2017, arXiv:1611.01576](https://arxiv.org/abs/1611.01576)).
- **Simplified recurrence.** The Simple Recurrent Unit keeps the recurrent matrix diagonal, so the sequential part is elementwise and can be fused into one kernel; its complexity is O(L·B·d) instead of the LSTM's O(L·B·d²) ([Lei et al., 2018](https://aclanthology.org/D18-1477.pdf)).
- **Slicing or rewriting the recurrence** (sliced RNNs, parallel scans for linear recurrences, FlashRNN kernels). These reduce the constant, but the depth stays `T` unless the recurrence is linear or restructured.

Transformers remove the chain for *training*: every position attends to every other in one matrix multiply. The nuance is that autoregressive *inference* is still sequential for a Transformer too, one token at a time; what changed is that the per-token work is cheap and cached, and that training no longer pays the `T`-step chain. For RNNs, both training and inference pay it.

## Recall

1. Why does a bidirectional layer double its parameter count and its output width?
2. For a bidirectional LSTM classifier, why is `output[:, -1]` the wrong summary, and what should you use?
3. What is the difference between sequence classification and sequence labelling, and which one wants a CRF?
4. Why can a bidirectional RNN not be used as a generation decoder?
5. What is the difference between teacher forcing and free running, and what problem does the mismatch cause?
6. What does the encoder-decoder bottleneck mean, and what fix did Bahdanau et al. propose?
7. Why is the sequential bottleneck a problem even though LSTMs solved vanishing gradients?

<details><summary>Answers</summary>

1. It runs two independent recurrences with separate weights, so the parameters double; their states are concatenated, so the per-position output is `2H` instead of `H`.
2. Because `output[:, -1]` is `[→h_T ; ←h_T]`, and `←h_T` is the *initial* backward state, which has seen only the last token. The summary is `[→h_T ; ←h_1]`, i.e. `torch.cat([h_n[-2], h_n[-1]], -1)`, or a pooled state.
3. Classification returns one label for the whole sequence (sentiment); labelling returns one label per token (POS, NER). The CRF belongs to labelling, where adjacent tags constrain each other.
4. The backward half reads the future tokens, which do not exist yet at generation time; it would be given the answer it is trying to predict. It also cannot stream.
5. Teacher forcing feeds the ground-truth prefix during training; free running feeds the model's own samples at inference. The mismatch is exposure bias: at inference the model is conditioned on contexts it never saw, so errors compound. Scheduled sampling mixes the two during training.
6. The encoder squeezes the whole source into one fixed vector `c`, so the decoder's only view of the input is that vector; BLEU degrades as sentences get longer. Bahdanau et al. let the decoder compute a different weighted context `c_t = Σ α_tj h_j` at each step, using all encoder states.
7. Because the `T`-step chain still cannot be parallelized: the sequential depth is O(T) and the path between distant positions is O(T). LSTM gates help the gradient along that path, but the computation remains sequential.

</details>

## The single fact

**An RNN is a step function, and "using" it means choosing its direction and its shape: bidirectional when the whole sequence is available (tagging, classification, encoders), causal when it must generate; many-to-one for a label, many-to-many for generation or per-token labelling, and encoder-decoder for sequence-to-sequence. The bidirectional wrapper doubles width and parameters for full context, the classification head compresses the sequence into one summary, generation feeds its own samples back (teacher forcing in training, beam or sampling at inference), and the encoder-decoder bridges the two through a fixed vector that attention later replaces. Under all of it sits the sequential bottleneck: O(T) dependent steps, O(T) path length, and no parallelization over time.**

## Sources

Primary papers:

- Schuster & Paliwal (1997), *Bidirectional Recurrent Neural Networks*, IEEE TSP 45(11):2673–2681. https://www.twosigma.com/articles/bidirectional-recurrent-neural-networks
- Graves & Schmidhuber (2005), *Framewise phoneme classification with bidirectional LSTM and other neural network architectures*, Neural Networks 18(5–6):602–610. https://pubmed.ncbi.nlm.nih.gov/16112549 · IJCNN version: https://sferics.idsia.ch/pub/juergen/ijcnn2005.pdf
- Hochreiter & Schmidhuber (1997), *Long Short-Term Memory*, Neural Computation 9(8):1735–1780.
- Cho et al. (2014), *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*, EMNLP. https://aclanthology.org/D14-1179
- Sutskever, Vinyals & Le (2014), *Sequence to Sequence Learning with Neural Networks*, NeurIPS. https://arxiv.org/abs/1409.3215
- Bahdanau, Cho & Bengio (2015), *Neural Machine Translation by Jointly Learning to Align and Translate*, ICLR. https://arxiv.org/abs/1409.0473
- Cho et al. (2014b), *On the Properties of Neural Machine Translation: Encoder–Decoder Approaches*, SSST-8. https://aclanthology.org/W14-4012
- Graves (2013), *Generating Sequences With Recurrent Neural Networks*. https://arxiv.org/abs/1308.0850
- Graves, Fernández, Gomez & Schmidhuber (2006), *Connectionist Temporal Classification*, ICML, pp. 369–376. https://dl.acm.org/doi/10.1145/1143844.1143891
- Huang, Xu & Yu (2015), *Bidirectional LSTM-CRF Models for Sequence Tagging*. https://arxiv.org/abs/1508.01991
- Bengio et al. (2015), *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks*. https://arxiv.org/abs/1506.03099
- Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS. https://arxiv.org/abs/1706.03762
- Bradbury et al. (2017), *Quasi-Recurrent Neural Networks*, ICLR. https://arxiv.org/abs/1611.01576
- Lei et al. (2018), *Simple Recurrent Units for Highly Parallelizable Recurrence*, EMNLP. https://aclanthology.org/D18-1477

Docs and explanations:

- PyTorch `nn.LSTM`: https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
- PyTorch `pack_padded_sequence`: https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html
- Dive into Deep Learning, bidirectional RNNs: https://d2l.ai/chapter_recurrent-modern/bi-rnn.html
- Dive into Deep Learning, beam search: https://d2l.djl.ai/chapter_recurrent-modern/beam-search.html
- Karpathy (2015), *The Unreasonable Effectiveness of Recurrent Neural Networks*: https://karpathy.github.io/2015/05/21/rnn-effectiveness/
- Keras bidirectional LSTM on IMDB: https://keras.io/examples/nlp/bidirectional_lstm_imdb/
