# 321 — Speech-Text Integration: Hearing Words

**Part:** 08 NLP & Applications
**Section:** Beyond Plain Text: Speech, Layout, Vision
**Status:** done

## What we are looking at

Automatic speech recognition (ASR) turns a waveform into words. The classical stack does it with three separately trained pieces: an **acoustic model** (audio → phone-like states), a **pronunciation lexicon** (phones → words) and a **language model** (which word sequences are likely). The interesting engineering is how hidden alignments are summed over and how the three pieces are compiled into one search graph.

Three generations matter here:

- **HMM-GMM** (dominant 1980s–2010s): hidden Markov models with Gaussian mixture emissions, triphones, tied states, then the same HMMs with a neural net on top of the states (DNN-HMM).
- **CTC** (2006): a neural network emits one symbol per frame, a blank separates repeats, and the loss marginalizes over every alignment.
- **WFST decoding**: H, C, L and G are composed into one weighted finite-state transducer (HCLG), determinized, minimized and searched with token passing.

```text
1952  Bell Labs recognizes 10 digits, one speaker            (Davis et al.)
~1972 HMMs applied to speech, independently at CMU and IBM   (Baker; Jelinek et al.)
1990s HMM-GMM + triphones + decision-tree tying become standard
2006  CTC loss for unsegmented sequences                     (Graves et al.)
2012  DNN-HMM hybrid: a neural net scores the HMM states     (Hinton et al.)
2015  attention encoder-decoder (LAS)                        (Chan et al.)
2016  RNN-T: streaming transducer with a prediction network (Graves)
2020  wav2vec 2.0 / HuBERT: self-supervised speech encoders
2022  Whisper: 680,000 hours of weak supervision, encoder-decoder Transformer
```

## The task and the metric

Given audio `x` of length `T`, ASR seeks the word sequence `W` that maximizes

```text
Ŵ = argmax_W p(W | x) = argmax_W p(x | W) · p(W)
```

because `p(x)` is the same for every candidate. This factorization is the classical one: `p(x | W)` is the acoustic model (via the lexicon and HMM), and `p(W)` is the language model. End-to-end models instead learn `p(W | x)` directly, but the decoding problem is the same shape.

The metric is **word error rate** (WER), the minimum edit distance at word level:

```text
WER = (S + D + I) / N
```

where `S` substitutions, `D` deletions, `I` insertions, and `N` words in the reference. Example: reference `the cat sat`, hypothesis `the cat is sad` has one substitution (`sat` → `sad`) and one insertion (`is`): `WER = 2/3 = 66.7%`. Because of insertions, WER can exceed 100%.

Character error rate (CER) is the same with characters, and is used for languages written without spaces (Chinese, Japanese) or to compare tokenizations. WER is only meaningful together with the text normalizer: casing, punctuation and number formatting can move it by several points.

## 1. The audio front end

Speech is sampled at 8 kHz (telephone), 16 kHz (microphone, and Whisper) or 48 kHz. At 16 kHz a 25 ms analysis window is 400 samples and a 10 ms hop is 160 samples, so one second becomes 100 frames.

Per frame: apply a Hamming window, take an FFT, square to a power spectrum, pass it through a bank of mel-spaced triangular filters, take the log, and optionally take a discrete cosine transform (DCT).

- **Log-mel filterbank**: keep the log energies, typically 40, 80 or 128 bands. Whisper uses 80 channels from 25 ms windows with a 10 ms stride, after resampling to 16 kHz. This is what most neural models eat.
- **MFCC**: DCT of the log-mel spectrum, keep 12 coefficients, add frame energy (13), then append deltas and double deltas → 39 dimensions. Classical HMM-GMM systems used 39-dim MFCCs (Sphinx tutorial; Jurafsky & Martin, ch. 15).

The mel scale is the perceptual frequency warp, `m = 2595 · log10(1 + f/700)` (equivalently `1127 · ln(1 + f/700)`).

Why compress at all? The raw waveform is ~16,000 numbers per second; the feature sequence is ~100 vectors of 39–80 numbers, which is 100–200× smaller and throws away pitch phase and other details phone identity does not need.

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="Front end: overlapping 25 millisecond windows every 10 milliseconds over the waveform, then FFT, mel filterbank, log and optional DCT, producing one feature row per frame and a T by 39 matrix.">
<defs><marker id="r321b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">waveform, zoomed in</text>
<path class="ln" d="M20,60 q10,-20 20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0 t20,0"/>
<path class="la" d="M20,84 V92 H140 V84"/>
<path class="la dash" d="M68,84 V92 H188 V84"/>
<path class="la dash" d="M116,84 V92 H236 V84"/>
<text class="s ac" x="20" y="108">25 ms = 400 samples</text>
<path class="ln" d="M20,118 H68" marker-end="url(#r321b)"/>
<text class="s m" x="80" y="122">10 ms hop = 160 samples</text>
<rect class="bx" x="5" y="140" width="86" height="38" rx="5"/>
<text x="48" y="164" text-anchor="middle">FFT</text>
<rect class="bx" x="111" y="140" width="86" height="38" rx="5"/>
<text x="154" y="164" text-anchor="middle">mel banks</text>
<rect class="bx" x="217" y="140" width="86" height="38" rx="5"/>
<text x="260" y="164" text-anchor="middle">log</text>
<rect class="bx" x="323" y="140" width="86" height="38" rx="5"/>
<text x="366" y="164" text-anchor="middle">DCT</text>
<rect class="bxa" x="429" y="140" width="86" height="38" rx="5"/>
<text x="472" y="164" text-anchor="middle">vector</text>
<path class="ln" d="M91,159 H109" marker-end="url(#r321b)"/>
<path class="ln" d="M197,159 H215" marker-end="url(#r321b)"/>
<path class="ln" d="M303,159 H321" marker-end="url(#r321b)"/>
<path class="ln" d="M409,159 H427" marker-end="url(#r321b)"/>
<text class="s m" x="48" y="192" text-anchor="middle">512 bins</text>
<text class="s m" x="154" y="192" text-anchor="middle">40 or 80</text>
<text class="s m" x="260" y="192" text-anchor="middle">compress</text>
<text class="s m" x="366" y="192" text-anchor="middle">optional</text>
<text class="s m" x="472" y="192" text-anchor="middle">39 numbers</text>
<text class="s m" x="66" y="220" text-anchor="end">t−2</text>
<rect class="bx" x="72" y="208" width="300" height="16" rx="2"/>
<text class="s m" x="66" y="242" text-anchor="end">t−1</text>
<rect class="bx" x="72" y="230" width="300" height="16" rx="2"/>
<text class="s m" x="66" y="264" text-anchor="end">t</text>
<rect class="bxa" x="72" y="252" width="300" height="16" rx="2"/>
<text class="s m" x="66" y="286" text-anchor="end">t+1</text>
<rect class="bx" x="72" y="274" width="300" height="16" rx="2"/>
<text class="s m" x="66" y="308" text-anchor="end">t+2</text>
<rect class="bx" x="72" y="296" width="300" height="16" rx="2"/>
<text class="s m" x="384" y="222">one row per 10 ms</text>
<text class="s m" x="384" y="242">39 columns</text>
<text class="s m" x="384" y="262">T rows per</text>
<text class="s m" x="384" y="278">utterance</text>
<text class="s m" x="384" y="304">≈ 100 rows/s</text>
</svg>
<figcaption>Windows overlap (25 ms window, 10 ms hop), so each frame is transformed into one feature vector and the utterance becomes a T × 39 (or T × 80) matrix.</figcaption>
</figure>

## 2. The HMM acoustic model

An HMM is a doubly stochastic process: a Markov chain over hidden states plus an emission distribution per state. With parameters `λ = (A, B, π)`, the likelihood of an observation sequence `O = o₁ … o_T` is

```text
p(O | λ) = Σ_Q π(q₁) · b(q₁, o₁) · ∏_{t=2..T} a(q_{t−1}, q_t) · b(q_t, o_t)
```

The sum over all `N^T` state paths looks intractable but factorizes into the **forward** recursion:

```text
α_t(j) = [ Σ_i α_{t−1}(i) · a_ij ] · b_j(o_t),        α₁(j) = π_j · b_j(o₁)
```

with the **backward** variables `β_t(i) = Σ_j a_ij · b_j(o_{t+1}) · β_{t+1}(j)`. Each is `O(N²T)` for `N` states and `T` frames, and `p(O | λ) = Σ_j α_T(j)`.

**Viterbi** replaces the sum with a max: `δ_t(j) = max_i δ_{t−1}(i) · a_ij · b_j(o_t)`, with backpointers. It returns the single best state path, which is what a decoder wants; the forward sum is what training needs.

**Baum-Welch** (EM for HMMs) alternates:

```text
ξ_t(i, j) = α_t(i) · a_ij · b_j(o_{t+1}) · β_{t+1}(j) / p(O | λ)
γ_t(i)    = α_t(i) · β_t(i) / p(O | λ)
```

then re-estimates `â_ij = Σ_t ξ_t(i, j) / Σ_t γ_t(i)`, `μ̂_j = Σ_t γ_t(j) · o_t / Σ_t γ_t(j)`, and the covariance and mixture weights the same way. The E-step is exactly the same forward-backward pattern CTC uses later.

### Phone topology, triphones and tying

Each phone is a small left-to-right HMM, typically three emitting states plus non-emitting entry and exit, with self-loops and forward skips. The emission `b_j(o_t)` is a **Gaussian mixture**:

```text
b_j(o_t) = Σ_m c_jm · N(o_t; μ_jm, Σ_jm)
```

with diagonal covariance (each dimension independent), typically 8–32 mixtures.

A phone in context is a **triphone** (left, centre, right), and a triphone state is what the model really needs. With ~40 phones that is ~64,000 triphones × 3 states × mixtures, far too many parameters. The fix is **state tying**: build a decision tree that asks questions about the left phone, right phone, centre phone and state position, and tie all leaves that share a pdf into a **senone**. Real systems end with a few thousand senones. The CMUSphinx training tutorial walks the standard stages: context-independent → context-dependent untied → build the tree → retrain tied.

### DNN-HMM

In a **hybrid DNN-HMM** the GMM is replaced by a neural net that predicts the senone posterior `p(s | o_t)`; the acoustic likelihood is recovered as

```text
p(o_t | s) ∝ p(s | o_t) / p(s)
```

where `p(s)` is the training-set state prior. Everything else (HMM transitions, lexicon, language model, decoder) stays. This was the 2012 jump that made neural nets the acoustic model of choice while keeping the WFST machinery.

<figure class="dg">
<svg viewBox="0 0 520 240" role="img" aria-label="A left-to-right HMM for one phone with three emitting states, self loops, forward transitions and Gaussian mixture emissions.">
<defs><marker id="r321c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M20,95 H88" marker-end="url(#r321c)"/>
<text class="s m" x="20" y="82">entry</text>
<circle class="bxa" cx="130" cy="95" r="30"/>
<text x="130" y="101" text-anchor="middle">s1</text>
<circle class="bxa" cx="260" cy="95" r="30"/>
<text x="260" y="101" text-anchor="middle">s2</text>
<circle class="bxa" cx="390" cy="95" r="30"/>
<text x="390" y="101" text-anchor="middle">s3</text>
<path class="ln" d="M160,95 H228" marker-end="url(#r321c)"/>
<text class="s m" x="194" y="85" text-anchor="middle">a12</text>
<path class="ln" d="M290,95 H358" marker-end="url(#r321c)"/>
<text class="s m" x="324" y="85" text-anchor="middle">a23</text>
<path class="ln" d="M420,95 H478" marker-end="url(#r321c)"/>
<text class="s m" x="448" y="82">exit</text>
<path class="la" d="M108,73 C90,30 170,30 152,73" marker-end="url(#r321c)"/>
<text class="s ac" x="130" y="26" text-anchor="middle">a11</text>
<path class="la" d="M238,73 C220,30 300,30 282,73" marker-end="url(#r321c)"/>
<text class="s ac" x="260" y="26" text-anchor="middle">a22</text>
<path class="la" d="M368,73 C350,30 430,30 412,73" marker-end="url(#r321c)"/>
<text class="s ac" x="390" y="26" text-anchor="middle">a33</text>
<rect class="bx" x="60" y="155" width="400" height="58" rx="6"/>
<text x="260" y="176" text-anchor="middle">emission per state: b(t) = Σ c · N(o; μ, Σ)</text>
<text class="s m" x="260" y="198" text-anchor="middle">GMM (classical) or a DNN over tied states (hybrid)</text>
</svg>
<figcaption>One phone is a left-to-right HMM: three emitting states, self loops for duration, forward arcs for progress, and a mixture model or neural net scoring each state.</figcaption>
</figure>

## 3. CTC: learning without an alignment

CTC removes the need for frame-level labels. The network outputs, at every frame, a distribution over the alphabet `Σ` plus a special **blank** symbol. For an input `x` and output sequence `π` of length `T`:

```text
p(π | x) = ∏_t y(π_t, t)
```

Many frame sequences correspond to the same label sequence. Define the collapsing function `B`: first merge consecutive identical symbols, then delete blanks. For example `h h _ e l l _ l o` → `h e l l o`. The CTC objective marginalizes over all alignments:

```text
p(l | x) = Σ_{π ∈ B⁻¹(l)} p(π | x)
```

The sum is computed on the **extended label sequence** `l′ = _, l₁, _, l₂, …, l_L, _` of length `2L + 1`, where `_` is blank. The forward variable `α_t(s)` covers paths that end at position `s` of `l′` at time `t`:

```text
α_t(s) = ( α_{t−1}(s) + α_{t−1}(s−1) + [l′_s ≠ _ and l′_s ≠ l′_{s−2}] · α_{t−1}(s−2) ) · y(l′_s, t)
```

The first term stays, the second advances one symbol, the third skips a blank when two different labels are adjacent. Then

```text
p(l | x) = α_T(|l′|) + α_T(|l′| − 1)
```

i.e. the final blank is optional. Training minimizes `−ln p(l | x)`; in probability form the gradient signal at frame `t` for symbol `k` is

```text
∂L/∂y(k, t) = y(k, t) − (1/Z_t) · Σ_{s ∈ lab(l, k)} α_t(s) · β_t(s),      Z_t = p(l | x)
```

where `lab(l, k)` is the set of positions in `l′` carrying symbol `k`. The forward-backward products say: of the probability mass that could pass through `k` at time `t`, how much actually belongs to this label sequence.

Decoding has two levels:

- **Best path**: take `argmax_k y(k, t)` at every frame, then collapse. Fast but it commits to one alignment.
- **Prefix beam search**: keep, for each partial label prefix, the summed probability over all alignments that collapse to it. Track blank-ending and non-blank-ending mass separately, because the next repeat is legal only after a blank. This is the standard CTC decoder and can be combined with a language model.

CTC's weakness is visible in the formula: the output distribution factorizes per frame, so labels are independent given `x`. It cannot learn that "q" is almost always followed by "u" except through what the encoder saw. That is why CTC systems are often paired with an external LM, and why RNN-T and attention decoders were invented.

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="CTC: two different frame alignments collapse to the same word cat, and the extended label sequence blank c blank a blank t blank with length seven allows stay, advance and skip-blank transitions.">
<defs><marker id="r321d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="20">two of the many frame alignments</text>
<rect class="bx" x="20" y="30" width="38" height="26" rx="3"/><text class="mono" x="39" y="48" text-anchor="middle">c</text>
<rect class="bx" x="66" y="30" width="38" height="26" rx="3"/><text class="mono" x="85" y="48" text-anchor="middle">_</text>
<rect class="bx" x="112" y="30" width="38" height="26" rx="3"/><text class="mono" x="131" y="48" text-anchor="middle">a</text>
<rect class="bx" x="158" y="30" width="38" height="26" rx="3"/><text class="mono" x="177" y="48" text-anchor="middle">_</text>
<rect class="bx" x="204" y="30" width="38" height="26" rx="3"/><text class="mono" x="223" y="48" text-anchor="middle">t</text>
<rect class="bx" x="250" y="30" width="38" height="26" rx="3"/><text class="mono" x="269" y="48" text-anchor="middle">_</text>
<rect class="bx" x="20" y="70" width="38" height="26" rx="3"/><text class="mono" x="39" y="88" text-anchor="middle">_</text>
<rect class="bx" x="66" y="70" width="38" height="26" rx="3"/><text class="mono" x="85" y="88" text-anchor="middle">c</text>
<rect class="bx" x="112" y="70" width="38" height="26" rx="3"/><text class="mono" x="131" y="88" text-anchor="middle">_</text>
<rect class="bx" x="158" y="70" width="38" height="26" rx="3"/><text class="mono" x="177" y="88" text-anchor="middle">a</text>
<rect class="bx" x="204" y="70" width="38" height="26" rx="3"/><text class="mono" x="223" y="88" text-anchor="middle">_</text>
<rect class="bx" x="250" y="70" width="38" height="26" rx="3"/><text class="mono" x="269" y="88" text-anchor="middle">t</text>
<text class="s m" x="310" y="48">collapse: merge repeats,</text>
<text class="s m" x="310" y="66">then drop blanks</text>
<text class="l" x="310" y="94">cat</text>
<text class="s m" x="20" y="128">extended sequence l′: blank, c, blank, a, blank, t, blank (length 2·3 + 1 = 7)</text>
<circle class="bx" cx="40" cy="190" r="17"/><text class="mono" x="40" y="196" text-anchor="middle">_</text>
<circle class="bxa" cx="105" cy="190" r="17"/><text class="mono" x="105" y="196" text-anchor="middle">c</text>
<circle class="bx" cx="170" cy="190" r="17"/><text class="mono" x="170" y="196" text-anchor="middle">_</text>
<circle class="bxa" cx="235" cy="190" r="17"/><text class="mono" x="235" y="196" text-anchor="middle">a</text>
<circle class="bx" cx="300" cy="190" r="17"/><text class="mono" x="300" y="196" text-anchor="middle">_</text>
<circle class="bxa" cx="365" cy="190" r="17"/><text class="mono" x="365" y="196" text-anchor="middle">t</text>
<circle class="bx" cx="430" cy="190" r="17"/><text class="mono" x="430" y="196" text-anchor="middle">_</text>
<path class="ln" d="M57,190 H86" marker-end="url(#r321d)"/>
<path class="ln" d="M122,190 H151" marker-end="url(#r321d)"/>
<path class="ln" d="M187,190 H216" marker-end="url(#r321d)"/>
<path class="ln" d="M252,190 H281" marker-end="url(#r321d)"/>
<path class="ln" d="M317,190 H346" marker-end="url(#r321d)"/>
<path class="ln" d="M382,190 H411" marker-end="url(#r321d)"/>
<path class="la" d="M113,175 Q137,138 162,175" marker-end="url(#r321d)"/>
<path class="la" d="M243,175 Q267,138 292,175" marker-end="url(#r321d)"/>
<text class="s ac" x="137" y="140" text-anchor="middle">skip blank</text>
<path class="lo" d="M28,204 C14,232 66,232 52,204" marker-end="url(#r321d)"/>
<text class="s ok" x="40" y="252" text-anchor="middle">stay</text>
<text class="s m" x="20" y="286">p(cat | x) = αT(7) + αT(6)</text>
<text class="s m" x="20" y="306">the final blank is optional; every other blank must be crossed by an advance</text>
</svg>
<figcaption>CTC sums over all alignments: the extended label sequence makes each alignment a path, and the forward-backward sum gives its total probability.</figcaption>
</figure>

## 4. WFST decoding: H ∘ C ∘ L ∘ G

A weighted finite-state transducer (WFST) maps input strings to output strings with weights. A path's weight is the `⊗`-product of its arc weights; a string's weight is the `⊕`-sum over all paths. Which `⊕, ⊗` pair is used is the **semiring**:

- **tropical**: `(min, +)`, weights are costs; shortest path = best path.
- **log**: `(−log Σ e^{−w}, +)`, weights are negative log probabilities; sums are proper probabilities.

Composition `T₁ ∘ T₂` matches `T₁`'s output labels with `T₂`'s input labels, multiplying weights. This is the whole trick: each knowledge source is a transducer, and one composition chain gives the search graph.

- **G** (grammar): words → words, an acceptor for the n-gram language model.
- **L** (lexicon): phones → words, one path per pronunciation.
- **C** (context): triphone windows → phones, expands each phone to its context-dependent version.
- **H** (HMM): HMM transition ids → context-dependent phones, including transition probabilities and emission labels.

Then

```text
HCLG = H ∘ C ∘ L ∘ G
```

maps a sequence of HMM transitions to a word sequence with acoustic, pronunciation and language weights all on the same path. Decoding is shortest path through HCLG given the acoustic scores of the current utterance.

### The three optimizations

1. **Determinization**: after composition there are many paths with the same input string. Determinization builds an automaton whose state is a *set* of original states plus residual weights, so each input string has exactly one path. It can blow up, and needs the twins property to terminate; disambiguation symbols (`#0`, `#1`, …) are inserted so it does terminate in practice.
2. **Minimization**: merge equivalent states. For weighted automata this needs determinization and a weight-pushing step first.
3. **Weight pushing**: compute a potential `V(q)` = total weight from `q` to the final states, then reweight each arc by `V(next)⁻¹ ⊗ w ⊗ V(prev)`. It keeps the total path weights but moves probability mass toward the start, which makes beam pruning far more effective because good paths separate early.

Kaldi's real recipe, from its graph documentation, is

```text
HCLG = asl(min(rds(det(H' o min(det(C o min(det(L o G))))))))
```

where `asl` = add self-loops, `rds` = remove disambiguation symbols, `H'` = H without self-loops (the decoder simulates those), and `det`/`min` are determinize/minimize in the log semiring. Kaldi deliberately avoids weight pushing and instead preserves stochasticity at each stage.

The payoff is large. On the NAB 40,000-word task (Mohri, Pereira & Riley), G alone is 1,339,664 states / 3,926,010 transitions; the determinized HCLG is 18,317,359 states / 21,237,992 transitions; after minimization the first-pass transducer is 2,616,948 states / 5,497,952 transitions. Decoding time drops from 12.5× real time for C ∘ L ∘ G to 0.7× real time for the minimized graph.

### Search and lattices

The decoder is a token-passing Viterbi beam search: each active HCLG state holds a token (accumulated cost, backpointer), tokens advance along arcs frame by frame with acoustic + graph cost, and states whose cost is worse than the best by more than the beam are pruned. Keeping all surviving alternatives instead of only the best token yields a **lattice**: a DAG of word hypotheses with acoustic and graph costs, later rescored by a stronger LM or used for n-best lists and confidence. Exact lattice generation in the WFST framework is its own careful algorithm (Povey et al., ICASSP 2012).

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="HCLG composition: H, C, L and G compose into HCLG, then determinize and minimize; on the NAB task the graph shrinks from 18.3 million states to 2.6 million and decoding from 12.5 times real time to 0.7.">
<defs><marker id="r321e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="20" width="100" height="46" rx="5"/>
<text class="l" x="60" y="40" text-anchor="middle">H</text>
<text class="s m" x="60" y="58" text-anchor="middle">HMM states</text>
<rect class="bxa" x="135" y="20" width="100" height="46" rx="5"/>
<text class="l" x="185" y="40" text-anchor="middle">C</text>
<text class="s m" x="185" y="58" text-anchor="middle">triphones</text>
<rect class="bxa" x="260" y="20" width="100" height="46" rx="5"/>
<text class="l" x="310" y="40" text-anchor="middle">L</text>
<text class="s m" x="310" y="58" text-anchor="middle">lexicon</text>
<rect class="bxa" x="385" y="20" width="100" height="46" rx="5"/>
<text class="l" x="435" y="40" text-anchor="middle">G</text>
<text class="s m" x="435" y="58" text-anchor="middle">word LM</text>
<text class="l" x="122" y="48" text-anchor="middle">∘</text>
<text class="l" x="247" y="48" text-anchor="middle">∘</text>
<text class="l" x="372" y="48" text-anchor="middle">∘</text>
<path class="ln" d="M250,66 V88" marker-end="url(#r321e)"/>
<rect class="bxo" x="110" y="90" width="280" height="38" rx="6"/>
<text x="250" y="114" text-anchor="middle">H ∘ C ∘ L ∘ G</text>
<path class="ln" d="M250,128 V150" marker-end="url(#r321e)"/>
<rect class="bx" x="110" y="152" width="280" height="38" rx="6"/>
<text x="250" y="176" text-anchor="middle">determinize → minimize</text>
<text class="h" x="20" y="222">NAB task, 40,000 words</text>
<text class="s mono" x="20" y="248">G</text>
<text class="s m" x="90" y="248">1.34M states · 3.93M arcs</text>
<text class="s mono" x="20" y="272">det(HCLG)</text>
<text class="s m" x="90" y="272">18.3M states · 21.2M arcs</text>
<text class="s mono" x="20" y="296">min(F)</text>
<text class="s m" x="90" y="296">2.62M states · 5.50M arcs</text>
<text class="s mono" x="20" y="320">decode</text>
<text class="s ok" x="90" y="320">12.5× real time → 0.7× real time</text>
</svg>
<figcaption>Each model is a transducer; composition joins them, determinization and minimization shrink the result, and the same graph decodes many times faster.</figcaption>
</figure>

## 5. From HMM-GMM to end-to-end

The HMM-GMM stack is modular but trained in pieces, and CTC is alignment-free but assumes frame independence. The modern families fill the gap in different ways.

- **LAS (Listen, Attend and Spell, 2015)**: an encoder turns frames into a shorter sequence, a decoder attends to it and predicts the next character conditioned on all previous ones. No HMM, no lexicon, no separate LM, but not streaming.
- **RNN-T (2016)**: a transcription network (encoder), a prediction network (an LM over previous outputs) and a joint network that outputs a distribution over labels plus blank. The blank lets the model emit fewer labels than frames, and the loss sums over the `(t, u)` output lattice with the same forward-backward trick as CTC. It is streaming and combines acoustic and language modelling, which is why it is popular in production dictation.
- **Conformer (2020)**: a Transformer block with convolution modules interleaved (macaron-style half-step feed-forward layers around attention and convolution) to capture both local and global patterns. On LibriSpeech it reports 2.1%/4.3% test-clean/test-other WER without an LM and 1.9%/3.9% with a 3-layer LSTM LM (118.8M parameters).
- **Self-supervised encoders**: wav2vec 2.0 masks latent frames and solves a contrastive task against quantized targets (78 conv feature encoder, 7 layers with strides 5,2,2,2,2,2,2 → 49 Hz, about 20 ms per frame), then fine-tunes with CTC. HuBERT instead masks frames and predicts k-means cluster IDs, refining the clusters from MFCCs to its own hidden units; WavLM adds denoising and prediction mixing. Their representations are now the common pretrained front end.
- **Whisper (2022)**: a sequence-to-sequence Transformer trained on 680,000 hours of weakly supervised audio (117,000 hours covering 96 other languages, 125,000 hours of X→en translation), on 80-channel log-mel features from 30-second chunks. Multitask behaviour (transcribe, translate, language ID, timestamps) is expressed as tokens in the decoder prompt. It is robust zero-shot but not streaming.

None of this made HMMs pointless: the HMM topology still describes phone duration, the WFST still compiles lexicon and LM, and CTC/RNN-T losses are still forward-backward sums. What changed is who supplies the acoustic distribution (GMM → DNN → pretrained encoder) and how much of the pipeline is learned jointly.

<figure class="dg">
<svg viewBox="0 0 520 355" role="img" aria-label="Four alignment families: HMM-GMM chains states, CTC sums over blank-separated alignments, RNN-T runs a time by label lattice, and attention decoders attend to any encoder frame.">
<defs><marker id="r321f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="45">HMM-GMM</text>
<rect class="bx" x="130" y="25" width="38" height="32" rx="4"/><text class="s mono" x="149" y="45" text-anchor="middle">s1</text>
<rect class="bx" x="184" y="25" width="38" height="32" rx="4"/><text class="s mono" x="203" y="45" text-anchor="middle">s2</text>
<rect class="bx" x="238" y="25" width="38" height="32" rx="4"/><text class="s mono" x="257" y="45" text-anchor="middle">s3</text>
<path class="ln" d="M168,41 H182" marker-end="url(#r321f)"/>
<path class="ln" d="M222,41 H236" marker-end="url(#r321f)"/>
<text class="s m" x="300" y="45">one state per frame</text>
<text class="h" x="10" y="110">CTC</text>
<rect class="bx" x="130" y="92" width="26" height="26" rx="3"/><text class="s mono" x="143" y="109" text-anchor="middle">c</text>
<rect class="bx" x="160" y="92" width="26" height="26" rx="3"/><text class="s mono" x="173" y="109" text-anchor="middle">_</text>
<rect class="bx" x="190" y="92" width="26" height="26" rx="3"/><text class="s mono" x="203" y="109" text-anchor="middle">a</text>
<rect class="bx" x="220" y="92" width="26" height="26" rx="3"/><text class="s mono" x="233" y="109" text-anchor="middle">_</text>
<rect class="bx" x="250" y="92" width="26" height="26" rx="3"/><text class="s mono" x="263" y="109" text-anchor="middle">t</text>
<text class="s m" x="300" y="110">sum over alignments</text>
<text class="h" x="10" y="185">RNN-T</text>
<path class="ln" d="M130,170 H184" marker-end="url(#r321f)"/>
<path class="ln" d="M130,190 H184" marker-end="url(#r321f)"/>
<path class="ln" d="M130,210 H184" marker-end="url(#r321f)"/>
<path class="ln" d="M150,160 V220" marker-end="url(#r321f)"/>
<path class="ln" d="M170,160 V220" marker-end="url(#r321f)"/>
<text class="s m" x="140" y="238" text-anchor="middle">time →</text>
<text class="s m" x="112" y="195" text-anchor="middle">label</text>
<text class="s m" x="300" y="195">blank moves time</text>
<text class="h" x="10" y="300">attention</text>
<rect class="bx" x="120" y="286" width="28" height="26" rx="3"/>
<rect class="bx" x="152" y="286" width="28" height="26" rx="3"/>
<rect class="bx" x="184" y="286" width="28" height="26" rx="3"/>
<rect class="bx" x="216" y="286" width="28" height="26" rx="3"/>
<rect class="bx" x="248" y="286" width="28" height="26" rx="3"/>
<text class="s m" x="198" y="330" text-anchor="middle">encoder frames</text>
<rect class="bxa" x="300" y="252" width="90" height="30" rx="4"/>
<text class="s" x="345" y="271" text-anchor="middle">decoder</text>
<path class="la" d="M320,282 L134,286" marker-end="url(#r321f)"/>
<path class="la" d="M330,282 L166,286" marker-end="url(#r321f)"/>
<path class="la" d="M340,282 L198,286" marker-end="url(#r321f)"/>
<path class="la" d="M350,282 L230,286" marker-end="url(#r321f)"/>
<path class="la" d="M360,282 L262,286" marker-end="url(#r321f)"/>
<text class="s m" x="410" y="271">soft alignment:</text>
<text class="s m" x="410" y="287">any frame, learned</text>
<text class="s m" x="20" y="350">all four marginalize over hidden alignments; they differ in what the search graph allows</text>
</svg>
<figcaption>The alignment assumption is the real difference between families: monotonic state chains, blank-based monotonic paths, a time-by-label lattice, or free attention.</figcaption>
</figure>

## 6. Practical notes and gotchas

- **Frame rate is a design knob.** 10 ms frames give 100 decisions/s; subsampling in the encoder (4× is common) turns that into 25 tokens/s, which is what makes attention over long audio affordable.
- **Blank dominance.** CTC often puts most mass on blank early in training. Framewise accuracy looks great (90%+) while the model outputs nothing; watch the label error rate, not frame accuracy.
- **Label error rate vs WER.** CTC is trained on characters or subwords; the decoder's LM and lexicon determine the word error rate. A lower CTC loss does not guarantee a lower WER.
- **Alignment is not unique.** HMM state paths, CTC alignments and RNN-T paths are all hidden. Training always sums (forward-backward) or maxes (Viterbi) over them; nothing is labelled frame by frame.
- **Numbers depend on the test set.** LibriSpeech test-clean is read audiobook speech and near-solved (1–3% WER); spontaneous conversation, accents and noise are far harder. Always report the set, the LM and whether the model saw the text.
- **Real-time factor (RTF)** = processing time / audio duration. The WFST numbers above (12.5× → 0.7×) are an early but still instructive example of how much graph optimization buys.
- **Streaming vs offline.** CTC and RNN-T can emit as audio arrives; a full attention decoder over a 30 s Whisper window cannot without chunking tricks.

## Sources

- Jurafsky & Martin, *Speech and Language Processing*, 3rd ed. draft (Aug 2026), ch. 15 (phonetics and feature extraction) and ch. 16 (ASR), plus Appendix A (HMMs). https://web.stanford.edu/~jurafsky/slp3/
- Alex Graves et al., *Connectionist Temporal Classification* (2006). https://www.cs.toronto.edu/~graves/icml_2006.pdf
- Mehryar Mohri, Fernando Pereira, Michael Riley, *Weighted Finite-State Transducers in Speech Recognition*, Computer Speech and Language (2002); and the longer Springer Handbook chapter. https://www.cs.nyu.edu/~mohri/pub/csl01.pdf
- Kaldi documentation: graph construction, FST algorithms, decoders, lattices, HMM topology, decision trees. https://kaldi-asr.org/doc/
- Daniel Povey et al., *The Kaldi Speech Recognition Toolkit*, ASRU 2011. https://www.danielpovey.com/files/2011_asru_kaldi.pdf
- Lawrence Rabiner, *A Tutorial on Hidden Markov Models* (1989); Jurafsky & Martin Appendix A for the worked forward/backward/Viterbi/Baum-Welch.
- CMUSphinx acoustic-model tutorial (MFCC 39, training stages). https://cmusphinx.github.io/wiki/tutorialam/
- Awni Hannun et al., *Deep Speech 2* (2015). https://arxiv.org/abs/1512.02595
- William Chan et al., *Listen, Attend and Spell* (2015). https://arxiv.org/abs/1508.01211
- Alex Graves, *Sequence Transduction with Recurrent Neural Networks* (RNN-T, 2012). https://arxiv.org/abs/1211.3711
- Anmol Gulati et al., *Conformer* (2020). https://arxiv.org/abs/2005.08100
- Alexei Baevski et al., *wav2vec 2.0* (2020). https://arxiv.org/abs/2006.11477
- Wei-Ning Hsu et al., *HuBERT* (2021). https://arxiv.org/abs/2106.07447
- Sanyuan Chen et al., *WavLM* (2021). https://arxiv.org/abs/2110.13900
- Alec Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper, 2022). https://arxiv.org/abs/2212.04356
- Daniel Park et al., *SpecAugment* (2019). https://arxiv.org/abs/1904.08779
- OpenFst library. https://www.openfst.org/
