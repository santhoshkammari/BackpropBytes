# 617 — Speech: ASR and TTS

**Part:** NLP & Applications
**Section:** Beyond Plain Text: Speech, Layout, Vision
**Status:** done
**Started:** 2026-12-21
**Method:** read the primary papers and official docs, cross-check every number in two sources

## What we are looking at

Speech crosses the text boundary in both directions: **ASR** (automatic speech recognition) turns a waveform into words, **TTS** (text-to-speech) turns words into a waveform, and a **speech LLM** does both inside one token model. The recurring problem in both directions is *alignment*: a second of audio is 16,000 numbers with no word boundaries, while its transcript is a few dozen tokens.

## 1. The signal: waveform → log-mel

Sources: `whisper/audio.py` (OpenAI Whisper code), Whisper model card, Radford et al. 2022.

- Audio is loaded mono at **16 kHz** as float in [-1, 1] (`load_audio` divides int16 by 32768). (checked in audio.py)
- The STFT uses `N_FFT = 400` (a 25 ms window) and `HOP_LENGTH = 160` (10 ms), so there are **100 frames per second**. (checked in audio.py)
- Each frame is projected onto **80 mel filters** (the code accepts 80 or 128), then `log10`, clamped to `max − 8`, and scaled `(x + 4) / 4`. (checked in audio.py)
- Whisper always takes a **30 s** input: 480,000 samples → **3000 mel frames**. Two conv layers (stride 2 in total) turn that into **1500 encoder positions, one per 20 ms**. (checked in audio.py)
- A short clip is padded and a long file trimmed to 30 s, so a 3 s clip costs the same encoder work as 30 s. (checked: `pad_or_trim`)

Why mel and not raw FFT bins: pitch perception is roughly logarithmic, so mel filters give fine resolution at low frequencies and coarse at high ones, and 80 numbers per frame is far cheaper than 201 FFT bins. The phase is discarded; a vocoder has to put it back when going the other way.

## 2. Scoring: WER and CER

Source: Wikipedia, *Word error rate*.

- **WER = (S + D + I) / N**, where S, D, I are substitutions, deletions and insertions after a dynamic-programming alignment, and N = S + D + C is the number of words in the reference. It is the word-level Levenshtein distance divided by reference length. (checked)
- It **can exceed 1.0** when insertions outnumber correct words; word accuracy `1 − WER` can go negative. (checked)
- **CER** is the same over characters, used for Chinese and Japanese, for children's speech, and whenever word boundaries are unreliable.
- Normalization (case, punctuation, digits vs number words) moves the score more than many model upgrades. Compare systems only under the same normalizer.

## 3. ASR lineage

### 3.1 HMM-GMM + WFST: the pre-neural stack

Sources: Wikipedia *Speech recognition*, Hannun *Sequence Modeling with CTC* (Distill), Rabiner 1989 (via Distill's bibliography).

The classic recognizer is a probabilistic pipeline:

- every **10 ms** frame becomes a feature vector (MFCCs: a cosine transform of the log spectrum);
- a **GMM** gives `p(frame | HMM state)`, with one HMM state per triphone;
- a **pronunciation lexicon** expands words into phones, and an **n-gram language model** scores word sequences;
- decoding searches the product graph `H ∘ C ∘ L ∘ G` (HMMs, context, lexicon, grammar) with Viterbi.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The pre-neural speech recognizer: audio frames go through a GMM acoustic model to HMM states, which are composed with a lexicon and a language model into one search graph, decoded by Viterbi into the most likely word sequence.">
<defs><marker id="r617a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The HMM-GMM recognizer</text>
<rect class="bx" x="20" y="36" width="130" height="44" rx="5"/>
<text class="s" x="85" y="54" text-anchor="middle">audio frames</text>
<text class="s m" x="85" y="71" text-anchor="middle">10 ms each, MFCC</text>
<path class="ln" d="M150,58 H176" marker-end="url(#r617a)"/>
<rect class="bxa" x="176" y="36" width="130" height="44" rx="5"/>
<text class="s" x="241" y="54" text-anchor="middle">GMM acoustic</text>
<text class="s m" x="241" y="71" text-anchor="middle">p(frame | state)</text>
<path class="ln" d="M306,58 H332" marker-end="url(#r617a)"/>
<rect class="bx" x="332" y="36" width="128" height="44" rx="5"/>
<text class="s" x="396" y="54" text-anchor="middle">HMM states</text>
<text class="s m" x="396" y="71" text-anchor="middle">triphones</text>
<rect class="bx" x="20" y="112" width="130" height="44" rx="5"/>
<text class="s" x="85" y="130" text-anchor="middle">lexicon L</text>
<text class="s m" x="85" y="147" text-anchor="middle">word → phones</text>
<rect class="bx" x="176" y="112" width="130" height="44" rx="5"/>
<text class="s" x="241" y="130" text-anchor="middle">context C</text>
<text class="s m" x="241" y="147" text-anchor="middle">triphone tying</text>
<rect class="bx" x="332" y="112" width="128" height="44" rx="5"/>
<text class="s" x="396" y="130" text-anchor="middle">grammar G</text>
<text class="s m" x="396" y="147" text-anchor="middle">n-gram LM</text>
<path class="ln" d="M85,156 V184" marker-end="url(#r617a)"/>
<path class="ln" d="M241,156 V184" marker-end="url(#r617a)"/>
<path class="ln" d="M396,156 V184" marker-end="url(#r617a)"/>
<rect class="bxa" x="20" y="184" width="440" height="40" rx="5"/>
<text class="s" x="240" y="209" text-anchor="middle">one search graph H ∘ C ∘ L ∘ G  →  Viterbi  →  best word sequence</text>
</svg>
<figcaption>Everything is composed into a single weighted-FST graph, and Viterbi finds the most likely path through it.</figcaption>
</figure>

The HMM likelihood underneath is `p(X) = Σ_A Π_t p(x_t | a_t) · p(a_t | a_{t−1})` (Distill derives this exactly). History: HMMs replaced dynamic time warping in the 1980s; IBM's Tangora reached a 20,000-word vocabulary by the mid-1980s; Sphinx-II (1992) was the first speaker-independent, large-vocabulary continuous recognizer (Wikipedia, checked).

Weaknesses: the acoustic model and language model are trained separately, frames are independent given the state, and features are hand-built.

### 3.2 Hybrid DNN-HMM

A deep net replaces the GMM to estimate `p(state | frame)`, while the HMM still supplies alignment, lexicon and LM. Deep acoustic models arrived in 2009–2012 (Hinton et al., Deng et al.); Wikipedia reports roughly a 30% error cut from deep learning in this era. It is the same graph with a better emission model.

### 3.3 CTC: alignment-free, frame-synchronous

Source: Graves et al. 2006 (ICML); Hannun, *Sequence Modeling with CTC* (Distill 2017).

- Add a **blank** symbol `ε` to the alphabet; the network emits one distribution per frame over `alphabet ∪ {ε}`.
- **Collapse** by merging repeated labels and then deleting blanks: `[c, c, ε, a, t, t] → cat`. A blank is required between two identical letters, so "hello" needs `l ε l`.
- The likelihood **marginalizes over every alignment**: `p(Y | X) = Σ_{A ∈ A_X,Y} Π_t p_t(a_t | X)`.
- Alignments are **monotonic and many-to-one**, so `|Y| ≤ |X|`.
- The naive sum is intractable: for T = 100 frames and U = 50 labels there are about **10^40** alignments. A forward-backward DP over `Z = [ε, y1, ε, …, yU, ε]` does it in `O(T·U)`. (checked in Distill)

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A CTC trellis for the output ab over four frames. Nodes alternate blank and label. A path can stay, move right one node, or skip a blank between two different labels. Two example paths through the trellis both spell ab after collapsing.">
<text class="h" x="20" y="22">CTC trellis: output "ab", T = 4</text>
<text class="s m" x="20" y="44">nodes: ε  a  ε  b  ε   (Z), one column per frame</text>
<text class="s m" x="470" y="44" text-anchor="end">t →</text>
<g>
<rect class="bx" x="30" y="60" width="70" height="30" rx="4"/><text class="s mono" x="65" y="80" text-anchor="middle">ε</text>
<rect class="bxa" x="30" y="96" width="70" height="30" rx="4"/><text class="s mono" x="65" y="116" text-anchor="middle">a</text>
<rect class="bx" x="30" y="132" width="70" height="30" rx="4"/><text class="s mono" x="65" y="152" text-anchor="middle">ε</text>
<rect class="bxa" x="30" y="168" width="70" height="30" rx="4"/><text class="s mono" x="65" y="188" text-anchor="middle">b</text>
<rect class="bx" x="30" y="204" width="70" height="30" rx="4"/><text class="s mono" x="65" y="224" text-anchor="middle">ε</text>
</g>
<g>
<rect class="bx" x="150" y="60" width="70" height="30" rx="4"/><text class="s mono" x="185" y="80" text-anchor="middle">ε</text>
<rect class="bxa" x="150" y="96" width="70" height="30" rx="4"/><text class="s mono" x="185" y="116" text-anchor="middle">a</text>
<rect class="bx" x="150" y="132" width="70" height="30" rx="4"/><text class="s mono" x="185" y="152" text-anchor="middle">ε</text>
<rect class="bxa" x="150" y="168" width="70" height="30" rx="4"/><text class="s mono" x="185" y="188" text-anchor="middle">b</text>
<rect class="bx" x="150" y="204" width="70" height="30" rx="4"/><text class="s mono" x="185" y="224" text-anchor="middle">ε</text>
</g>
<g>
<rect class="bx" x="270" y="60" width="70" height="30" rx="4"/><text class="s mono" x="305" y="80" text-anchor="middle">ε</text>
<rect class="bxa" x="270" y="96" width="70" height="30" rx="4"/><text class="s mono" x="305" y="116" text-anchor="middle">a</text>
<rect class="bx" x="270" y="132" width="70" height="30" rx="4"/><text class="s mono" x="305" y="152" text-anchor="middle">ε</text>
<rect class="bxa" x="270" y="168" width="70" height="30" rx="4"/><text class="s mono" x="305" y="188" text-anchor="middle">b</text>
<rect class="bx" x="270" y="204" width="70" height="30" rx="4"/><text class="s mono" x="305" y="224" text-anchor="middle">ε</text>
</g>
<g>
<rect class="bx" x="390" y="60" width="70" height="30" rx="4"/><text class="s mono" x="425" y="80" text-anchor="middle">ε</text>
<rect class="bxa" x="390" y="96" width="70" height="30" rx="4"/><text class="s mono" x="425" y="116" text-anchor="middle">a</text>
<rect class="bx" x="390" y="132" width="70" height="30" rx="4"/><text class="s mono" x="425" y="152" text-anchor="middle">ε</text>
<rect class="bxa" x="390" y="168" width="70" height="30" rx="4"/><text class="s mono" x="425" y="188" text-anchor="middle">b</text>
<rect class="bx" x="390" y="204" width="70" height="30" rx="4"/><text class="s mono" x="425" y="224" text-anchor="middle">ε</text>
</g>
<path class="lo" d="M100,111 L150,111"/>
<path class="lo" d="M220,111 L270,111"/>
<path class="lo" d="M340,111 L390,111"/>
<path class="lo" d="M100,183 L150,183"/>
<path class="lo" d="M220,183 L270,183"/>
<path class="lo" d="M340,183 L390,183"/>
<path class="la" d="M100,111 L150,147"/>
<path class="la" d="M220,147 L270,147"/>
<path class="la" d="M340,147 L390,183"/>
<text class="s m" x="20" y="258">A path may stay, step right, or skip a blank between two</text>
<text class="s m" x="20" y="276">different labels. Sum over all paths = p("ab" | X).</text>
</svg>
<figcaption>The DP merges paths that reach the same node, which is why the intractable sum becomes O(T·U).</figcaption>
</figure>

CTC's weakness is the **conditional independence** of outputs given X, so it cannot learn its own language model; in practice you add an external LM during beam search, with a word-insertion bonus (Distill). Its strength is speed: all frames are classified in one pass, which suits streaming. Deep Speech 2 trained CTC models in English and Mandarin and reached human-worker parity on some benchmarks (paper).

### 3.4 Attention encoder-decoder (LAS)

Source: Chan et al., *Listen, Attend and Spell* (2015/2016).

- A **pyramidal RNN encoder** ("listener") consumes filter-bank frames and subsamples time.
- An **attention RNN decoder** ("speller") emits characters one at a time, conditioning on all previously emitted characters: no independence assumption.
- On a Google voice-search subset it got **14.1% WER** with no dictionary or LM, **10.3%** with LM rescoring over 32 beams, against **8.0%** for the CLDNN-HMM of the time. (checked in the abstract)

The trade: better fluency and a learned alignment, but autoregressive decoding (one forward pass per output token) and no monotonicity guarantee: cross-attention may look anywhere in the encoder at each step. Whisper is this family.

### 3.5 RNN-T: the streaming transducer

Source: Graves, *Sequence Transduction with Recurrent Neural Networks* (2012).

Three parts: an encoder over audio, a **prediction network** over the labels emitted so far, and a **joint network** that at every step chooses either *blank* (advance audio) or the next label (advance output). It removes CTC's independence assumption and, unlike CTC, allows the output to be longer than the input (Distill's bibliographic note). The blank lets it wait for more audio, so it streams naturally.

### 3.6 Self-supervised encoders and big Transformers

- **wav2vec 2.0** (2020): contrastive self-supervised training on unlabeled audio. With all labeled LibriSpeech data it reaches **1.8 / 3.3 WER** on test-clean/test-other; with ten minutes of labels plus 53k hours unlabeled it still reaches **4.8 / 8.2**. (abstract)
- **Conformer** (2020): convolution for local patterns plus attention for global context; **2.1 / 4.3 WER** on LibriSpeech test/test-other without a language model. (abstract)
- **Whisper** (2022): the same encoder-decoder idea trained on **680,000 hours** of weakly supervised internet audio, then evaluated zero-shot. Sizes run from 39M to 1550M parameters. (model card, README)

### 3.7 Whisper in detail

Sources: Radford et al. 2022; Whisper model card; Whisper README.

- **680,000 hours** total: 65% English (438k h), 18% non-English audio with English transcripts (126k h), 17% matched non-English transcripts (117k h, **98 languages**). (model card)
- Trained on multilingual transcription, translation into English, language identification and voice activity detection, all as token sequences with special tokens. (README)
- Inference slides a 30 s window over the file and decodes each window autoregressively. (README)
- It approaches human accuracy and robustness on many benchmarks without fine-tuning. (abstract)
- Known failure: **hallucination** (text that was never spoken), repetition, and uneven quality across languages. (model card)
- It is not streaming: the fixed 30 s window and sequential decoder impose latency. Real-time captioning needs chunking with overlap, or a streaming architecture (RNN-T, chunked attention).

## 4. TTS lineage

### 4.1 The two-stage recipe

Text → normalization and grapheme-to-phoneme → **acoustic model** → mel spectrogram → **vocoder** → waveform.

Vocoder lineage:

- **Griffin-Lim**: estimate phase from magnitude iteratively; cheap and buzzy.
- **WaveNet** (2016): autoregressive over raw samples with dilated causal convolutions; a huge quality jump, but sampling one sample at a time is slow (abstract).
- **HiFi-GAN** (2020): GAN vocoder that models periodic waveforms; 22.05 kHz at **167.9× faster than real time on one V100**, quality close to human in its MOS. (abstract)

### 4.2 Neural acoustic models

- **Tacotron** (2017): characters → frame-level audio in one net, **3.82 MOS** on a 5-point scale, already beating a production parametric system. (abstract)
- **Tacotron 2** (ICASSP 2018): characters → mel, then a modified WaveNet vocoder; **4.53 MOS vs 4.58** for professionally recorded speech. (abstract)
- **FastSpeech** (2019): feed-forward Transformer with a **length regulator**; durations come from a teacher's attention. It generates mel in parallel: **270× faster mel generation** and **38× faster end-to-end** than autoregressive Transformer TTS, fixes skipped/repeated words, and allows speed control. (abstract)
- **FastSpeech 2** (2020): train on ground truth instead of teacher output, condition on duration, pitch and energy; **3× faster training**. (abstract)
- **VITS** (2021): VAE + normalizing flow + adversarial decoder + stochastic duration predictor in one end-to-end net; MOS comparable to ground truth on LJSpeech. (abstract)

### 4.3 Codec LMs and flow matching

- **VALL-E** (2023): encode audio into neural-codec tokens and treat TTS as a conditional language model. Trained on **60k hours** of English, it clones an unseen voice zero-shot from a **3-second** prompt, keeping emotion and the acoustic environment. (abstract)
- **F5-TTS** (2024): non-autoregressive **flow matching** with a Diffusion Transformer; no duration model, no phoneme aligner (text is padded to the speech length with filler tokens); RTF **0.15** on a 100k-hour multilingual set, with zero-shot and code-switching. (abstract)
- The two families now are **codec-token LMs** (VALL-E, Bark, Moshi) and **continuous flow/diffusion** (F5, Grad-TTS).

### 4.4 Evaluation

MOS and CMOS from listeners (expensive, noisy), speaker similarity by embedding cosine, intelligibility by re-running ASR on the output and reporting WER/CER, and speed by RTF and first-chunk latency.

## 5. Speech LLMs

Two ways to put speech and an LLM together.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: cascade ASR, then a text LLM, then TTS, which loses prosody and adds latency. Bottom: a native speech model turns audio into tokens, runs one LLM, and decodes text and audio tokens back. Moshi runs user and model audio in two parallel streams.">
<defs><marker id="r617b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Cascade vs native speech LLM</text>
<text class="s m" x="20" y="44">cascade</text>
<rect class="bx" x="20" y="54" width="104" height="40" rx="5"/><text class="s" x="72" y="78" text-anchor="middle">ASR</text>
<path class="ln" d="M124,74 H148" marker-end="url(#r617b)"/>
<rect class="bxa" x="148" y="54" width="104" height="40" rx="5"/><text class="s" x="200" y="78" text-anchor="middle">text LLM</text>
<path class="ln" d="M252,74 H276" marker-end="url(#r617b)"/>
<rect class="bx" x="276" y="54" width="104" height="40" rx="5"/><text class="s" x="328" y="78" text-anchor="middle">TTS</text>
<text class="s wa" x="392" y="70">text</text>
<text class="s wa" x="392" y="86">bottleneck</text>
<text class="s m" x="20" y="130">native</text>
<rect class="bx" x="20" y="140" width="104" height="40" rx="5"/><text class="s" x="72" y="158" text-anchor="middle">audio tokens</text><text class="s m" x="72" y="173" text-anchor="middle">codec</text>
<path class="ln" d="M124,160 H148" marker-end="url(#r617b)"/>
<rect class="bxa" x="148" y="140" width="104" height="40" rx="5"/><text class="s" x="200" y="164" text-anchor="middle">one LLM</text>
<path class="ln" d="M252,160 H276" marker-end="url(#r617b)"/>
<rect class="bx" x="276" y="140" width="104" height="40" rx="5"/><text class="s" x="328" y="158" text-anchor="middle">text + audio</text><text class="s m" x="328" y="173" text-anchor="middle">tokens</text>
<text class="s ok" x="392" y="156">keeps tone,</text>
<text class="s ok" x="392" y="172">overlap</text>
<text class="s m" x="20" y="218">Moshi: two streams at once, 160 ms theoretical latency</text>
<rect class="bxo" x="20" y="230" width="210" height="34" rx="5"/><text class="s" x="125" y="252" text-anchor="middle">user speech → tokens</text>
<rect class="bxo" x="250" y="230" width="210" height="34" rx="5"/><text class="s" x="355" y="252" text-anchor="middle">model speech → tokens</text>
<path class="lo" d="M230,247 H250" marker-end="url(#r617b)"/>
<text class="s m" x="20" y="288">Both streams feed the same model, so it hears you while it talks.</text>
</svg>
<figcaption>The cascade throws away everything that is not words; the native model keeps the audio and pays for it in data and complexity.</figcaption>
</figure>

- **Cascade** (ASR → text LLM → TTS): simple, reuses the strongest text model, but the transcript is a bottleneck (no emotion, no overlapping speakers), latency adds up, and errors compound.
- **Native** (audio tokens → LLM → audio tokens): keeps paralinguistics and handles overlap, but needs large paired corpora and a codec.

Landmarks:

- **AudioLM** (2022): audio → discrete tokens, then language modeling. Semantic tokens from a masked audio LM capture long-term structure; acoustic tokens from a neural codec capture fidelity. It continues speech while keeping speaker and prosody, with no transcript. (abstract)
- **Qwen-Audio** (2023): an audio encoder feeding an LLM, trained on **30+ tasks** across speech, natural sounds, music and songs; Qwen-Audio-Chat adds multi-turn dialogue. (abstract)
- **SeamlessM4T** (2023): one model for ASR, speech-to-text, speech-to-speech, text-to-text and text-to-speech translation in **up to 100 languages**, built on w2v-BERT 2.0 trained with 1M hours of open speech. (abstract)
- **Moshi** (2024): full-duplex spoken dialogue as speech-to-speech generation; two parallel codec streams (user and model) plus time-aligned text "Inner Monologue" tokens. It reports **160 ms theoretical** and **200 ms practical** latency. (abstract)
- **Whisper encoders** are also used as the audio front end of ordinary LLMs for understanding, while codec LMs handle generation.

## 6. The alignment thread

HMM forced alignment → CTC marginalization → attention alignment → transducer → token LMs. Each step gives up a hand-built constraint: CTC drops the HMM state graph but keeps monotonicity; attention drops monotonicity but needs autoregression; RNN-T keeps monotonicity and output dependence by adding blanks; speech LLMs drop explicit alignment and learn it inside attention.

## 7. Numbers worth keeping

| Thing | Number |
|---|---|
| Whisper input | 30 s = 480,000 samples → 3000 mel frames → 1500 encoder states, 20 ms each |
| Whisper training | 680,000 h; 98 non-English languages; 39M–1550M parameters |
| CTC alignment count | ~10^40 for T = 100, U = 50 |
| LAS vs HMM | 14.1% WER (no LM) / 10.3% (LM) vs 8.0% CLDNN-HMM |
| wav2vec 2.0 | 4.8 / 8.2 WER with 10 min labels + 53k h unlabeled |
| Tacotron 2 | 4.53 MOS vs 4.58 human |
| FastSpeech | 270× faster mel, 38× end-to-end |
| HiFi-GAN | 167.9× real time on a V100 |
| Moshi | 160 ms theoretical / 200 ms practical latency |

## 8. Open questions

- Streaming attention (monotonic or chunked) versus RNN-T: which wins at equal latency?
- Speech-to-speech evaluation is immature: WER on a re-ASR misses prosody, emotion and naturalness.
- Whisper's hallucination on silence and noise is still a production hazard; VAD plus a no-speech threshold helps but does not fix it.
- Multilingual coverage: 98 languages in training, but quality tracks the hours per language.
