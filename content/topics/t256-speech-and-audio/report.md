# 256 — Speech and Audio: Waveforms, Spectrograms, CTC, Whisper and Tacotron

**Part:** 06 Sequence Models & Transformers › Transformers Beyond Text

**Status:** done

**Method:** primary papers, official code and documentation, cross-checked against independent secondary papers

---

## 1. Why audio is the hard modality

Text arrives already discrete: a sentence is a few dozen tokens. Audio arrives as a continuous pressure wave sampled tens of thousands of times per second. Thirty seconds of 16 kHz speech is **480,000 floating-point numbers**; the same thirty seconds of text is maybe a hundred words. Any Transformer that wants to handle speech must first answer three questions:

1. **What is the unit?** One sample, one spectrogram frame, one 20 ms encoder state, or one codec token?
2. **What is the time scale?** Self-attention over 480,000 samples is impossible; over 1,500 encoder states it is routine.
3. **What is the alignment?** Speech frames and text tokens have no known correspondence, and their lengths differ.

Every model in this note is an answer to those three questions. The answers cluster into three families:

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three interfaces between audio and a Transformer. Raw waveform: 16,000 samples per second go through a learned convolutional encoder, as in WaveNet or wav2vec 2.0. Spectrogram: 100 frames per second of 80 mel bins go through a stem and encoder, as in Whisper or AST. Discrete codec tokens: a neural codec emits a few dozen tokens per second that a plain language model can consume, as in AudioLM, VALL-E or MusicGen.">
<defs><marker id="r256a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three ways to put audio into a Transformer</text>
<text class="s m" x="20" y="48">raw waveform</text>
<rect class="bx" x="20" y="56" width="130" height="44" rx="6"/>
<text class="s mono" x="85" y="75" text-anchor="middle">16,000 values/s</text>
<text class="s m" x="85" y="91" text-anchor="middle">480,000 per 30 s</text>
<path class="ln" d="M150,78 H182" marker-end="url(#r256a)"/>
<rect class="bxa" x="184" y="56" width="276" height="44" rx="6"/>
<text class="s" x="200" y="75">learned conv encoder → Transformer</text>
<text class="s m" x="200" y="91">WaveNet · wav2vec 2.0 · HuBERT</text>
<text class="s m" x="20" y="136">spectrogram</text>
<rect class="bx" x="20" y="144" width="130" height="44" rx="6"/>
<text class="s mono" x="85" y="163" text-anchor="middle">100 frames/s</text>
<text class="s m" x="85" y="179" text-anchor="middle">80 mel bins each</text>
<path class="ln" d="M150,166 H182" marker-end="url(#r256a)"/>
<rect class="bxa" x="184" y="144" width="276" height="44" rx="6"/>
<text class="s" x="200" y="163">conv stem → encoder → decoder</text>
<text class="s m" x="200" y="179">Whisper · AST · Conformer</text>
<text class="s m" x="20" y="224">discrete tokens</text>
<rect class="bx" x="20" y="232" width="130" height="44" rx="6"/>
<text class="s mono" x="85" y="251" text-anchor="middle">~50–75 tokens/s</text>
<text class="s m" x="85" y="267" text-anchor="middle">neural audio codec</text>
<path class="ln" d="M150,254 H182" marker-end="url(#r256a)"/>
<rect class="bxa" x="184" y="232" width="276" height="44" rx="6"/>
<text class="s" x="200" y="251">codec-token language model</text>
<text class="s m" x="200" y="267">AudioLM · VALL-E · MusicGen</text>
</svg>
<figcaption>Same audio, three interfaces: keep the samples, keep the spectrogram, or quantize to tokens. The choice decides how much of the model is really a language model.</figcaption>
</figure>

The rest of this note follows the second path in detail (waveform → spectrogram → mel → Transformer), because it is the path Whisper and Tacotron share, then covers the two ends of the task: speech-to-text with CTC and Whisper, and text-to-speech with Tacotron.

---

## 2. Waveform: raw audio

### 2.1 What a waveform is

A microphone converts air pressure to a voltage; an analog-to-digital converter **samples** that voltage at a fixed rate and **quantizes** each sample to a fixed number of bits. Whisper's loader asks ffmpeg for 16-bit little-endian PCM at **16,000 Hz, mono**, then divides by 32,768 to get floats in `[-1, 1]` (`whisper/audio.py`, `load_audio`). One second is 16,000 numbers; a 30-second chunk is 480,000.

- 16-bit mono at 16 kHz = 32,000 bytes/s = **256 kbit/s**.
- The same audio at 8 kHz (narrowband telephony) = 128 kbit/s; at 44.1 kHz stereo = 1.41 Mbit/s.
- In `int16`, the values run from −32,768 to 32,767; in float, roughly −1.0 to 1.0.

### 2.2 The sampling theorem and why 16 kHz

Nyquist–Shannon says a signal bandlimited to B Hz can be reconstructed exactly from samples at a rate **greater than 2B**. So:

| Sample rate | Highest frequency kept | Typical use |
|---|---|---|
| 8 kHz | 4 kHz | telephone speech (300–3400 Hz band) |
| 16 kHz | 8 kHz | speech recognition (Whisper, wav2vec) |
| 22.05 kHz | 11 kHz | older speech synthesis, some music |
| 44.1 kHz | 22.05 kHz | music (CD) |

Human hearing spans roughly **20 Hz to 20 kHz**, but speech intelligibility is carried mostly below 8 kHz, so 16 kHz is the standard ASR compromise: half the data of 32 kHz with almost no loss in word accuracy. Frequencies above the Nyquist limit do not disappear harmlessly; they **alias** back into the band as false low tones, which is why decimation always low-pass filters first.

### 2.3 Waveforms in neural models

WaveNet (van den Oord et al., 2016, arXiv:1609.03499) modeled raw audio directly: μ-law companding squeezed each sample to **256 values**, and a stack of dilated causal convolutions predicted one sample at a time conditioned on all previous samples. It works, but autoregression at 16,000 steps per second is slow. wav2vec 2.0 (Baevski et al., 2020, arXiv:2006.11477) kept the raw waveform only at the front: a convolutional feature encoder with a 25 ms receptive field and ~20 ms stride turns 16 kHz samples into a 49 Hz sequence, which a Transformer then models. That "learned front end + Transformer" pattern is the direct ancestor of Whisper's fixed front end.

---

## 3. Spectrogram: time meets frequency

### 3.1 The short-time Fourier transform

A waveform mixes time and frequency: one number per instant, no direct notion of pitch. The Fourier transform gives frequency content but throws away time. The **short-time Fourier transform (STFT)** does both: cut the signal into overlapping short frames, window each frame, and take the FFT.

For Whisper: frame length `n_fft = 400` samples (25 ms at 16 kHz), hop `160` samples (10 ms), Hann window. Each 400-sample frame produces a 201-bin one-sided spectrum (0 to 8,000 Hz in steps of 40 Hz). Thirty seconds gives **3,000 frames**, so the complex STFT is `201 × 3,000`.

- **Window length** sets the time-frequency trade-off: `Δf ≈ 1/T`. A 25 ms window resolves about 40 Hz; a 10 ms window would resolve 100 Hz but smear fast transients.
- **Hop length** sets the frame rate: 10 ms hop = 100 frames/s. This is the "video frame rate" of speech models.
- Whisper takes the **power** spectrum (`|STFT|²`), drops the last frame, and applies the mel filterbank (`log_mel_spectrogram` in `whisper/audio.py`).

### 3.2 Magnitude, phase and Griffin-Lim

A spectrogram usually keeps only magnitude; phase is discarded because it is hard to predict and perceptually less critical. But magnitude alone does not invert to audio. Griffin & Lim (1984, DOI 10.1109/TASSP.1984.1164317) showed you can alternate between "this is the magnitude we want" and "this is a signal consistent with the current STFT estimate", and converge to a plausible phase. Tacotron 1 used exactly this (`Griffin-Lim reconstruction` in its architecture figure), which is why its audio sounds slightly metallic; neural vocoders later replaced it.

### 3.3 Log compression

Power spectra span many orders of magnitude. Compression (log, dB, or Whisper's `log10` then `(x + 4) / 4`) makes quiet phonemes visible and brings values into a range optimizers like. Whisper clamps the log-mel to at most 8 units below its maximum before scaling, so a loud burst cannot swamp the rest.

### 3.4 A spectrogram is an image

Once you have a `frequency × time` matrix, a Transformer can treat it like a picture. The Audio Spectrogram Transformer (Gong et al., 2021, arXiv:2104.01778) splits a log-mel spectrogram into overlapping patches exactly as ViT does with pixels, and reaches **0.485 mAP on AudioSet, 95.6% on ESC-50 and 98.1% on Speech Commands V2** with no convolution at all. The reason speech Transformers still often use a conv stem (Whisper) is efficiency: a stride-2 convolution halves the sequence before attention starts.

---

## 4. Mel-spectrogram: modeling perception

### 4.1 The mel scale

Human pitch perception is roughly logarithmic: the jump from 100 to 200 Hz sounds much larger than 2,000 to 2,100 Hz. The **mel scale** was built from listeners' judgments of equal pitch distance (Stevens, Volkmann & Newman, 1937, JASA, DOI 10.1121/1.1915893), with 1,000 mel anchored at 1,000 Hz.

There are two common formulas:

- **HTK / O'Shaughnessy:** `m = 2595 · log10(1 + f/700)`.
- **Slaney (librosa's default):** linear below 1 kHz at `200/3` Hz per mel, logarithmic above.

librosa implements both (`librosa/core/convert.py`, `hz_to_mel`), and Whisper's filterbank was generated with `librosa.filters.mel(sr=16000, n_fft=400, n_mels=80)`, i.e. the Slaney default. The two agree that low frequencies get fine resolution and high frequencies coarse resolution; they differ in exact curvature.

### 4.2 The filterbank

A mel spectrogram is a matrix multiply: `mel = M @ power_spectrum`, where `M` is `n_mels × (n_fft/2 + 1)`. Each row is a triangle centered on one mel-spaced frequency, rising from zero to one and back. With 80 triangles over 0–8 kHz, the low-frequency triangles are narrow (a few hundred Hz) and the high-frequency ones are thousands of Hz wide. The result is `80 × 3,000` for a 30-second Whisper input: 201 bins compressed to 80, with the perceptually redundant high-frequency detail averaged away.

The same idea in classical features: **MFCCs** apply a discrete cosine transform to the log-mel spectrum and keep ~13 coefficients (Davis & Mermelstein, 1980, DOI 10.1109/TASSP.1980.1163420). The DCT decorrelates the overlapping filter outputs and compresses them further. **PLP** (Hermansky, 1990, DOI 10.1121/1.399423) adds equal-loudness and intensity-loudness curves. Modern neural models usually stop at log-mel and let the network learn the rest; Whisper never uses MFCCs.

### 4.3 Why mel helps

- It matches pitch perception, so the model spends capacity where humans discriminate.
- It reduces the input by 2.5× (201 → 80) with little loss for speech.
- It smooths harmonic fine structure, making the representation more robust to speaker pitch.
- It is a fixed, non-learned front end: no parameters, no training data needed, and the same features work for ASR, TTS and audio classification.

The price is that mel is a hand-designed approximation of the cochlea. Critical-band (Bark) and ERB scales are closer to auditory filters, and several models learn the filterbank instead; wav2vec 2.0's first layer is exactly a learned version of it.

---

## 5. Automatic speech recognition (ASR)

### 5.1 The task

Given an audio sequence `x = (x1 … xT)` and a transcript `y = (y1 … yU)`, learn `p(y | x)`. `T` and `U` differ by orders of magnitude: 30 seconds is 3,000 spectrogram frames (or 1,500 Whisper encoder states), while its transcript may be 50 characters. There is **no frame-level alignment** in the training data.

Ambiguity is real: homophones ("write" / "right"), accents, noise, and disfluencies. That is why ASR systems pair an acoustic model with a language model, implicitly or explicitly.

### 5.2 The metric

**Word error rate** is the normalized edit distance:

`WER = (S + D + I) / N`

where S, D, I are substitutions, deletions and insertions after aligning hypothesis to reference, and N is the number of reference words. It can exceed 100%. The CTC paper defines the same quantity over labels as **label error rate (LER)** (Graves et al., 2006, eq. 1). Whisper's text normalizer exists because WER also punishes harmless formatting differences (punctuation, casing, contractions), which can inflate zero-shot numbers by a lot.

### 5.3 The lineage

| Era | Approach | Alignment handled by |
|---|---|---|
| 1980s–2000s | HMM-GMM + pronunciation lexicon + n-gram LM | HMM states and EM (Rabiner, 1989, DOI 10.1109/5.18626) |
| 2012 | Hybrid DNN-HMM | HMM, with a neural net scoring states (Hinton et al., 2012, DOI 10.1109/MSP.2012.2205597) |
| 2006 | CTC | Marginalize over frame alignments |
| 2012 | RNN-T | CTC + a prediction network, no frame independence (Graves, 2012, arXiv:1211.3711) |
| 2016 | LAS / attention encoder-decoder | Learned cross-attention (Chan et al., 2016, arXiv:1508.01211) |
| 2020 | Conformer | Attention + convolution, 2.1/4.3 WER on LibriSpeech (Gulati et al., 2020, arXiv:2005.08100) |
| 2020–21 | wav2vec 2.0 / HuBERT / WavLM | Self-supervised pretraining, then CTC or attention fine-tuning |
| 2022 | Whisper | One weak-supervision multitask model, no fine-tuning |

Two competing ideas run through the table. **CTC-style** models assume the output at each frame is conditionally independent given the input, which makes the loss a clean sum over alignments but ignores the language in the output. **Attention-style** models let the decoder see what it already wrote, which captures language but has no guarantee of monotonic alignment. RNN-T and hybrid CTC/attention try to get both.

Self-supervised speech models deserve their own line: wav2vec 2.0 masks latent frames and solves a contrastive task against quantized targets; HuBERT masks frames and predicts k-means cluster IDs of MFCC or learned features (100 clusters to start, 20 ms frame rate); WavLM adds denoising. Fine-tuned on 960 h of LibriSpeech, wav2vec 2.0 reaches **1.8 / 3.3 WER** on test-clean/test-other (arXiv:2006.11477), and HuBERT matches or beats it (arXiv:2106.07447). SUPERB (Yang et al., 2021, arXiv:2105.01051) standardized the downstream evaluation.

---

## 6. CTC: the alignment trick

### 6.1 The problem

For a 10-frame input and the label "cat", there are many valid alignments: `c c _ a t`, `_ c a a t`, `c _ a t _`, … A naive cross-entropy would need one chosen alignment, which the data does not provide. CTC (Graves, Fernández, Gómez & Schmidhuber, 2006, ICML, DOI 10.1145/1143844.1143891) sums over all of them.

### 6.2 The mechanism

1. Add a **blank** symbol to the output vocabulary: a `K + 1`-way softmax per frame.
2. A **path** `π` is one symbol per frame; its probability is `p(π|x) = Π_t y_{π_t}^t`, the conditional-independence assumption.
3. A many-to-one **collapse** `B` merges repeated labels and then removes blanks: `B(_cc_aa_t_) = cat`. Note `aa → a` but `a_a → aa`; the blank is what separates double letters.
4. The label probability is the sum over all paths that collapse to it: `p(y|x) = Σ_{π ∈ B⁻¹(y)} p(π|x)`.
5. Train with `L = −ln p(y|x)`.

### 6.3 Forward-backward in O(T·U)

Insert blanks around the label: `l' = _ c _ a _ t _`, length `2U + 1 = 7` for "cat". Define `α_t(s)` as the total probability of all paths that produce `l'_{1:s}` by time `t`. The recursion only allows staying, moving one step, or moving two steps when the two labels differ and neither is blank:

`α_t(s) = (α_{t−1}(s) + α_{t−1}(s−1) + [l'_s ≠ blank ∧ l'_s ≠ l'_{s−2}] · α_{t−1}(s−2)) · y_{l'_s}^t`

with `α_1(1) = y_blank^1`, `α_1(2) = y_{l_1}^1`, and `p(y|x) = α_T(2U+1) + α_T(2U)`. A backward pass `β` gives the gradient: for each output unit, sum `α_t(s)β_t(s)/y` over the states where that unit occurs. The cost is `O(T·U)`, linear in both lengths, and requires `T ≥ U`.

### 6.4 Decoding

- **Best-path (greedy):** take the argmax symbol at each frame, then collapse. Cheap, not guaranteed to find the most probable label sequence.
- **Prefix beam search:** keep the best `k` prefixes and merge paths that collapse to the same prefix. It is the standard CTC decoder and what production systems use.

### 6.5 What CTC buys and costs

Buys: no segmentation, one loss, any frame-independent encoder (RNN, CNN, Transformer, Conformer), and a natural streaming mode.

Costs: the conditional-independence assumption ignores output history; peaks tend to be spiky and misaligned; repeated labels need blanks, which lengthens sequences. RNN-T removes the independence assumption by adding a prediction network, and attention decoders remove it by conditioning on the whole prefix. Hybrid CTC/attention models train both losses and use CTC to constrain the attention alignment.

---

## 7. Whisper: encoder-decoder at web scale

Whisper (Radford et al., 2022, arXiv:2212.04356) is the clearest "Transformer beyond text" case: an ordinary encoder-decoder Transformer whose input is audio and whose output is text.

### 7.1 Architecture

- **Input:** 30 s of 16 kHz audio → 80-channel log-mel spectrogram, 25 ms windows, 10 ms hop → `80 × 3000`. (large-v3 uses 128 mel bins; the paper's models use 80.)
- **Stem:** `Conv1d(80 → d, k=3, stride=1)` + GELU, then `Conv1d(d → d, k=3, stride=2)` + GELU. Sequence length halves to **1,500**, one position per 20 ms.
- **Encoder:** sinusoidal positional embeddings + `N` pre-activation Transformer blocks, final LayerNorm.
- **Decoder:** learned positional embeddings, causal self-attention, cross-attention to the 1,500 encoder states, tied input/output embeddings, context 448 tokens.
- **Vocabulary:** GPT-2 byte-level BPE, refit for multilingual models; 51,866 tokens in large-v3.

Model family from the paper's Table 1 and the repository README:

| Model | Layers | Width | Heads | Parameters |
|---|---|---|---|---|
| tiny | 4 | 384 | 6 | 39M |
| base | 6 | 512 | 8 | 74M |
| small | 12 | 768 | 12 | 244M |
| medium | 24 | 1024 | 16 | 769M |
| large | 32 | 1280 | 20 | 1,550M |
| turbo | 4 decoder layers | 1280 | 20 | 809M |

### 7.2 The multitask token format

The decoder is an **audio-conditional language model**, and the prompt tells it which task to do. A typical sequence is:

`<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|> Hello, world. <|endoftext|>`

- language token (99 possible) or `<|nospeech|>`,
- task token `<|transcribe|>` or `<|translate|>`,
- timestamp mode: timestamp tokens interleaved with text, quantized to **20 ms** (two 10 ms frames),
- optional previous transcript as context, for long-form coherence.

This one format covers transcription, translation to English, language identification, voice activity detection and timestamp prediction. That is the "beyond text" move: a single model replaces a pipeline of separate systems.

### 7.3 Training and results

680,000 hours of audio paired with internet transcripts; 117,000 hours in 96 other languages and 125,000 hours of translation data. Audio is cut into 30 s segments; no data augmentation or regularization was used for the original models. The point was **zero-shot robustness**, not beating LibriSpeech SOTA: Whisper large-v2 scores **2.7 WER on LibriSpeech test-clean**, but averages **12.8 WER across 12 datasets** where a LibriSpeech-matched supervised wav2vec 2.0 baseline averages 29.3, a 55.2% relative reduction (paper Table 2). On in-distribution data the gap looks small; off-distribution it is the whole story.

### 7.4 Limits

- Fixed 30 s window: long audio needs buffered decoding, and errors drift across windows.
- Hallucination on silence or noise: the decoder is a language model and will happily invent fluent text. WhisperX (Bain et al., 2023, arXiv:2303.00747) attacks this with VAD, cut-and-merge, and forced phoneme alignment for word timestamps.
- Uneven multilingual quality; translation only into English.
- 20 ms timestamps are coarse for word-level use.
- It was trained on web transcripts, so it inherits their biases and errors.

---

## 8. Whisper's audio modality: what actually enters the model

A "modality" in a multimodal Transformer is not just a data type; it is an **interface contract**. For Whisper the contract has four clauses:

1. **Fixed analogue-to-sequence front end.** Audio is resampled to 16 kHz, cut or padded to exactly 30 s, converted to an 80-bin log-mel spectrogram with a non-learned filterbank, and normalized. No part of this is trained.
2. **A learned but short stem.** Two convolutions, one with stride 2, turn `80 × 3000` into `1500 × d`. After this, the audio is just a sequence of vectors, like text tokens.
3. **Cross-attention as the bridge.** The decoder's text states query the encoder's audio states. Audio never enters the decoder's self-attention; it is side information, exactly like an image in a vision-language model's cross-attention block.
4. **A text-only output head.** Everything the model says is BPE text (plus timestamp and task tokens). Audio in, text out.

This contract explains both Whisper's strengths and its limits. It is easy to batch (fixed 30 s), easy to multitask (one token format), and cheap relative to raw waveform models (1,500 states for 30 s, 50 Hz). It cannot stream without re-running windows, it throws away phase, and it cannot produce audio.

Compare the alternatives:

| Model | Audio interface | What the Transformer sees | Output |
|---|---|---|---|
| WaveNet | μ-law samples | 16,000 steps/s, causal conv | next sample |
| wav2vec 2.0 / HuBERT | learned conv encoder | 49–50 Hz latent frames | CTC or fine-tuned head |
| Whisper | fixed log-mel + conv stem | 50 Hz encoder states | text tokens |
| AST | log-mel patches | ~patch grid, ViT-style | class token |
| AudioLM / VALL-E / MusicGen | neural codec | discrete tokens at ~50–75 Hz | next codec token |

The frontier since 2022 has been to move down this table: replace the fixed spectrogram with learned discrete tokens so that audio becomes "just another language" a standard LLM can model. VALL-E (Wang et al., 2023, arXiv:2301.02111) does this for TTS with 60,000 hours of speech and a 3-second speaker prompt; AudioLM (Borsos et al., 2022, arXiv:2209.03143) combines semantic tokens from a masked speech model with acoustic codec tokens; MusicGen (Copet et al., 2023, arXiv:2306.05284) generates music with a single-stage token LM.

---

## 9. Tacotron: text to speech

TTS is ASR reversed, but not symmetrically: one text can be spoken many ways (prosody, duration, speaker), so the mapping is one-to-many and the model must commit to a rhythm. The classical pipeline was text analysis → acoustic model → vocoder; Tacotron collapsed it to characters → spectrogram → waveform.

### 9.1 Tacotron (Wang et al., 2017, arXiv:1703.10135)

- Character embeddings → pre-net → **CBHG encoder** (1-D convolution bank + highway network + bidirectional GRU).
- Attention-based GRU decoder with an **output reduction factor** `r` (2 for the reported MOS): each decoder step predicts `r` mel frames, which shortens the attention sequence.
- The seq2seq target is an **80-band mel spectrogram**. A post-processing net (also CBHG) converts it to a **linear-scale spectrogram**, and Griffin-Lim turns that into audio.
- 24 kHz audio, 50 ms frames, 12.5 ms hop, 2,048-point FFT, pre-emphasis 0.97.
- **MOS 3.82** on US English, better than a production parametric system.

The weak point is attention alignment: autoregressive decoders can repeat or skip text, especially on long or out-of-domain sentences. Tacotron 2 addresses it directly.

### 9.2 Tacotron 2 (Shen et al., 2018, arXiv:1712.05884)

- Encoder: 3 conv layers + a bidirectional LSTM over characters.
- Decoder: 2-layer LSTM with a pre-net, **location-sensitive attention** that feeds cumulative attention weights back in, so the alignment is encouraged to move forward monotonically.
- 80-bin mel filterbank from **125 Hz to 7.6 kHz**, log-compressed, 12.5 ms hop; a 5-layer convolutional post-net predicts a residual.
- Vocoder: a modified **WaveNet** conditioned on mel, with a mixture-of-logistics output at the sample level.
- **MOS 4.53** vs **4.58** for professionally recorded speech.

The mel spectrogram is the pivot: it is compact enough for the sequence model to predict and detailed enough for the vocoder to invert. That is exactly the same 80-bin representation Whisper consumes, which is why the two systems are two directions of one interface.

### 9.3 After Tacotron

- **Vocoders:** WaveNet (slow), WaveGlow (flow), HiFi-GAN (Kong et al., 2020, arXiv:2010.05646; 167.9× faster than real time on a V100), iSTFTNet.
- **Parallel TTS:** FastSpeech (Ren et al., 2019, arXiv:1905.09263) predicts durations and generates all mel frames at once, 270× faster than autoregressive Transformer TTS; VITS (Kim et al., 2021, arXiv:2106.06103) goes end-to-end with a VAE, normalizing flows and a GAN.
- **Codec language models:** VALL-E and AudioLM treat TTS as next-token prediction over neural codec tokens, unifying it with LLMs.

---

## 10. The shared picture

Speech and text are not two unrelated modalities; they are two views of the same sequence at very different rates.

| Stage | Rate | Shape for 30 s | What is kept |
|---|---|---|---|
| waveform | 16,000 /s | 480,000 | everything, including phase |
| STFT | 100 /s | 201 × 3,000 | magnitude + phase |
| mel | 100 /s | 80 × 3,000 | magnitude, perceptually weighted |
| Whisper encoder | 50 /s | 1,500 × d | learned context |
| text | ~3–5 tokens/s | ~100 tokens | words |

Every successful speech Transformer is a bet about where to sit on this ladder. Whisper bets on a fixed mel front end plus a strong text decoder. wav2vec bets on learning the front end. AudioLM bets on quantizing all the way to tokens. The interesting engineering is not "which is best" but "which interface makes the next task easy": a fixed 30 s window makes batching and multitasking trivial, discrete tokens make a plain LLM applicable, and raw samples make high-fidelity generation possible at the cost of sequence length.

---

## 11. Recall

1. Why is there a blank symbol in CTC, and what would break without it?
2. Whisper's encoder sees 1,500 positions for 30 s. Where did the factor of two come from, and where did the other factor of 100 come from?
3. Why does Tacotron 2 predict mel first and then run a vocoder, instead of predicting the waveform directly?
4. What does the mel scale do to a linear spectrogram, and why is that useful for speech?
5. What do wav2vec 2.0 and Whisper disagree about at the very front of the model?

<details><summary>Answers</summary>

1. The blank separates repeated labels (`aa` collapses to `a`, but `a_a` is `aa`) and gives the model a "nothing here" state. Without it, every frame would have to emit a label and repeated letters would be impossible to represent.
2. The 30 s × 16 kHz = 480,000 samples become 3,000 frames at the 10 ms hop (factor 100), then 1,500 positions after the stride-2 convolution (factor 2). One encoder position is 20 ms.
3. Mel is a low-dimensional, smooth target that a sequence model can predict reliably, and the one-to-many waveform detail is left to a generative vocoder. Predicting raw samples directly is much longer and harder to train.
4. It warps the frequency axis so equal distances correspond to equal perceived pitch, which gives fine resolution at low frequencies and coarse at high ones. It also compresses 201 bins to 80.
5. wav2vec 2.0 learns its convolutional feature extractor from raw waveform; Whisper uses a fixed log-mel filterbank and only learns the two convolution layers after it.

</details>

---

## 12. Sources

Primary papers and code read for this note:

- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), arXiv:2212.04356 · https://arxiv.org/abs/2212.04356
- OpenAI Whisper code: `whisper/audio.py`, `whisper/model.py`, `whisper/__init__.py` · https://github.com/openai/whisper
- Graves et al., *Connectionist Temporal Classification*, ICML 2006 · DOI 10.1145/1143844.1143891 · https://www.cs.toronto.edu/~graves/icml_2006.pdf
- Wang et al., *Tacotron*, arXiv:1703.10135 · https://arxiv.org/abs/1703.10135
- Shen et al., *Tacotron 2*, arXiv:1712.05884 · https://arxiv.org/abs/1712.05884
- van den Oord et al., *WaveNet*, arXiv:1609.03499 · https://arxiv.org/abs/1609.03499
- Baevski et al., *wav2vec 2.0*, arXiv:2006.11477 · https://arxiv.org/abs/2006.11477
- Hsu et al., *HuBERT*, arXiv:2106.07447 · https://arxiv.org/abs/2106.07447
- Chen et al., *WavLM*, arXiv:2110.13900 · https://arxiv.org/abs/2110.13900
- Babu et al., *XLS-R*, arXiv:2111.09296 · https://arxiv.org/abs/2111.09296
- Gulati et al., *Conformer*, arXiv:2005.08100 · https://arxiv.org/abs/2005.08100
- Chan et al., *Listen, Attend and Spell*, arXiv:1508.01211 · https://arxiv.org/abs/1508.01211
- Graves, *Sequence Transduction with Recurrent Neural Networks*, arXiv:1211.3711 · https://arxiv.org/abs/1211.3711
- Park et al., *SpecAugment*, arXiv:1904.08779 · https://arxiv.org/abs/1904.08779
- Gong et al., *AST: Audio Spectrogram Transformer*, arXiv:2104.01778 · https://arxiv.org/abs/2104.01778
- Kong et al., *HiFi-GAN*, arXiv:2010.05646 · https://arxiv.org/abs/2010.05646
- Ren et al., *FastSpeech*, arXiv:1905.09263 · https://arxiv.org/abs/1905.09263
- Kim et al., *VITS*, arXiv:2106.06103 · https://arxiv.org/abs/2106.06103
- Borsos et al., *AudioLM*, arXiv:2209.03143 · https://arxiv.org/abs/2209.03143
- Wang et al., *VALL-E*, arXiv:2301.02111 · https://arxiv.org/abs/2301.02111
- Copet et al., *MusicGen*, arXiv:2306.05284 · https://arxiv.org/abs/2306.05284
- Wu et al., *CLAP*, arXiv:2206.04769 · https://arxiv.org/abs/2206.04769
- Zeghidour et al., *SoundStream*, arXiv:2107.03312 · https://arxiv.org/abs/2107.03312
- Bain et al., *WhisperX*, arXiv:2303.00747 · https://arxiv.org/abs/2303.00747
- Yang et al., *SUPERB*, arXiv:2105.01051 · https://arxiv.org/abs/2105.01051
- Mohamed et al., *Self-Supervised Speech Representation Learning: A Review*, arXiv:2205.10643 · https://arxiv.org/abs/2205.10643

Classic references:

- Stevens, Volkmann & Newman, *A Scale for the Measurement of the Psychological Magnitude Pitch*, JASA 1937 · DOI 10.1121/1.1915893
- Griffin & Lim, *Signal Estimation from Modified Short-Time Fourier Transform*, IEEE TASSP 1984 · DOI 10.1109/TASSP.1984.1164317
- Davis & Mermelstein, *Comparison of Parametric Representations for Monosyllabic Word Recognition*, IEEE TASSP 1980 · DOI 10.1109/TASSP.1980.1163420
- Hermansky, *Perceptual Linear Predictive (PLP) Analysis of Speech*, JASA 1990 · DOI 10.1121/1.399423
- Rabiner, *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*, Proc. IEEE 1989 · DOI 10.1109/5.18626
- Hinton et al., *Deep Neural Networks for Acoustic Modeling in Speech Recognition*, IEEE Signal Processing Magazine 2012 · DOI 10.1109/MSP.2012.2205597

Documentation:

- SciPy `scipy.signal.stft` · https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.stft.html
- librosa `hz_to_mel` and `filters.mel` · https://librosa.org/doc/latest/
- Hugging Face `openai/whisper-large-v3` config · https://huggingface.co/openai/whisper-large-v3
