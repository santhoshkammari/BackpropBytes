# 619 — Time-Series Foundation Models

**Part:** Classical Machine Learning
**Status:** done
**Scope:** what a time-series foundation model is, how Chronos, TimesFM and Moirai turn a series into tokens, what they are trained on, how GIFT-Eval and fev-bench measure them, and when they actually beat ARIMA, ETS and Theta.

## The one-paragraph version

A time-series foundation model (TSFM) is a forecaster pretrained on millions of series from many domains, then used zero-shot on a series it has never seen. The hard part is representation: a series is a continuous, variable-length vector, not a word. Chronos quantizes values into a fixed vocabulary; TimesFM, Moirai, Chronos-Bolt and Chronos-2 embed patches. Once a series is a sequence of tokens, a standard transformer and a standard loss (cross-entropy, negative log-likelihood, or pinball) do the rest. They are pretrained on tens to hundreds of billions of observations, scored on GIFT-Eval and fev-bench, and they beat classical models most clearly when you have many short heterogeneous series, covariates, or a need for quantiles. Classical models still win on some single long series, sparse or volatile data, finance, and long horizons. Neither family dominates.

## Why a series is not a sentence

| | Text | Time series |
|---|---|---|
| Unit | word / subword | real value, or a patch of values |
| Vocabulary | finite, shared | unbounded, continuous |
| Length | tens to millions | tens to millions, any frequency |
| Invariance | none | shift and scale: the same shape at level 10 and level 10,000 |
| Dimensions | one sequence | one to thousands of variates, plus covariates |
| Horizon | not a concept | unknown at training time, must be flexible |
| Signal | grammar carries meaning | noise often dominates the pattern |

This is why every TSFM has to answer one question first: **what is a token?** Everything else (architecture, head, context length) follows from that answer.

## Route 1 — value tokens (Chronos)

Chronos keeps the text analogy almost literally ([Chronos, arXiv:2403.07815](https://arxiv.org/abs/2403.07815)).

1. **Scale.** Subtract the context median (m = 0) and divide by the mean absolute value of the historical context, `s = (1/C) Σ |x_i|`.
2. **Quantize.** Clip to the representable range and map each scaled value into one of B uniform bins with centres `c_1 < … < c_B` on `[-15, +15]`. The paper uses a vocabulary of 4096 tokens *including* the special `PAD` and `EOS` tokens.
3. **Model.** Feed the token sequence to an ordinary T5 encoder-decoder (20M to 710M parameters). The loss is categorical cross-entropy, exactly as in language modelling.
4. **Forecast.** Sample several token trajectories autoregressively, dequantize each token to its bin centre, multiply back by `s`, and keep the samples as the predictive distribution.

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="Chronos pipeline. The raw context is scaled by the mean absolute value of the context. Each scaled value is clipped and mapped to the nearest of 4096 bin centres between minus 15 and plus 15. A T5 encoder-decoder is trained with cross-entropy to predict the next token. At forecast time the model samples token sequences, dequantizes each token to its bin centre and multiplies by the scale, giving a fan of forecast samples.">
<defs><marker id="n619b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Chronos: values become tokens, tokens become samples</text>
<text class="h" x="20" y="54">1 · context</text>
<text class="s m" x="20" y="70">one value per step</text>
<rect class="bx" x="150" y="44" width="30" height="24"/><text class="s mono" x="165" y="60" text-anchor="middle">3.0</text>
<rect class="bx" x="182" y="44" width="30" height="24"/><text class="s mono" x="197" y="60" text-anchor="middle">4.2</text>
<rect class="bx" x="214" y="44" width="30" height="24"/><text class="s mono" x="229" y="60" text-anchor="middle">5.1</text>
<rect class="bx" x="246" y="44" width="30" height="24"/><text class="s mono" x="261" y="60" text-anchor="middle">4.8</text>
<rect class="bx" x="278" y="44" width="30" height="24"/><text class="s mono" x="293" y="60" text-anchor="middle">5.5</text>
<rect class="bx" x="310" y="44" width="30" height="24"/><text class="s mono" x="325" y="60" text-anchor="middle">4.9</text>
<text class="h" x="20" y="112">2 · scale</text>
<text class="s m" x="20" y="128">divide by mean |x|</text>
<rect class="bxa" x="150" y="98" width="230" height="30"/>
<text class="s mono" x="265" y="117" text-anchor="middle">s = (1/C) Σ |x_i|</text>
<text class="h" x="20" y="170">3 · quantize</text>
<text class="s m" x="20" y="186">clip, then nearest bin</text>
<rect class="bx" x="150" y="156" width="26" height="22"/><rect class="bx" x="178" y="156" width="26" height="22"/><rect class="bx" x="206" y="156" width="26" height="22"/><rect class="bx" x="234" y="156" width="26" height="22"/><rect class="bxa" x="262" y="156" width="26" height="22"/><rect class="bx" x="290" y="156" width="26" height="22"/><rect class="bx" x="318" y="156" width="26" height="22"/><rect class="bx" x="346" y="156" width="26" height="22"/><rect class="bx" x="374" y="156" width="26" height="22"/><rect class="bx" x="402" y="156" width="26" height="22"/>
<text class="s m" x="150" y="196">range [−15, +15] · 4096 tokens incl. PAD, EOS</text>
<text class="h" x="20" y="228">4 · model</text>
<text class="s m" x="20" y="244">cross-entropy loss</text>
<rect class="bxa" x="150" y="214" width="40" height="24"/><text class="s mono" x="170" y="230" text-anchor="middle">t1</text>
<rect class="bxa" x="194" y="214" width="40" height="24"/><text class="s mono" x="214" y="230" text-anchor="middle">t2</text>
<rect class="bxa" x="238" y="214" width="40" height="24"/><text class="s mono" x="258" y="230" text-anchor="middle">t3</text>
<rect class="bxa" x="282" y="214" width="40" height="24"/><text class="s mono" x="302" y="230" text-anchor="middle">t4</text>
<path class="ln" d="M322,226 H342" marker-end="url(#n619b)"/>
<rect class="bx" x="344" y="210" width="140" height="36"/>
<text class="h" x="414" y="226" text-anchor="middle">T5</text>
<text class="s m" x="414" y="240" text-anchor="middle">encoder–decoder</text>
<text class="h" x="20" y="286">5 · forecast</text>
<text class="s m" x="20" y="302">N sampled paths</text>
<rect class="bx" x="150" y="272" width="90" height="30"/><text class="s" x="195" y="292" text-anchor="middle">sample</text>
<path class="ln" d="M240,287 H256" marker-end="url(#n619b)"/>
<rect class="bx" x="258" y="272" width="90" height="30"/><text class="s" x="303" y="292" text-anchor="middle">× s</text>
<path class="ln" d="M348,287 H364" marker-end="url(#n619b)"/>
<line class="gr" x1="366" y1="270" x2="366" y2="304"/>
<line class="gr" x1="366" y1="304" x2="470" y2="304"/>
<path class="la" d="M366,290 L400,284 L432,278 L470,282"/>
<path class="ln" d="M366,290 L400,292 L432,288 L470,292"/>
<path class="ln dash" d="M366,290 L400,298 L432,300 L470,300"/>
<path class="ln" d="M414,246 V260 H195 V270" marker-end="url(#n619b)"/>
</svg>
<figcaption>The Chronos pipeline: scale by the mean absolute value, quantize into fixed bins, predict token by token, then dequantize and rescale. Every later Chronos keeps the outer shape and changes the unit and the head.</figcaption>
</figure>

Consequences worth remembering:

- The sequence length equals the number of observations: a 512-point history is 512 tokens. The paper's context is 512 and its horizon is 64.
- The model can represent multimodal and skewed distributions because it predicts a categorical distribution over bins, then samples.
- The range is fixed: tokens cover only `[-15s, +15s]`. Spiky or strongly trending series fall outside it. The paper itself calls this a limitation and suggests standardizing as a heuristic in those cases.
- There is no covariate input, no multivariate input, and sampling one token at a time is slow.

**Chronos-Bolt** kept the language-model loss but changed the unit to a patch: the context is chunked into patches, a T5 encoder reads them, and a decoder emits a *direct multi-step* quantile forecast for the whole horizon. The Hugging Face card reports the result: up to 250× faster and 20× more memory-efficient than the original Chronos of the same size, trained on nearly 100 billion observations, with sizes from 9M to 205M parameters ([amazon/chronos-bolt-base](https://huggingface.co/amazon/chronos-bolt-base)).

## Route 2 — patch tokens (TimesFM, Moirai, Chronos-Bolt, Chronos-2)

A patch is a group of contiguous observations treated as one token. A linear layer or residual MLP maps `[x_1 … x_P]` to one vector, so the sequence shrinks by a factor of P.

**TimesFM** makes three design choices that the paper argues for directly ([TimesFM, arXiv:2310.10688](https://arxiv.org/abs/2310.10688)):

- *Input patching:* input patch length 32, so a 512-point context is 16 tokens instead of 512.
- *Decoder-only, causal attention:* the model predicts the next patch from all previous patches, trained in parallel over the context.
- *Longer output patch:* output patch length 128. One output token predicts four times more future than the input patch it came from, so a 512-step horizon needs four decode steps, not sixteen.
- *Patch masking:* part of the first patch is masked at random during training so the model has seen every context length from 1 to the maximum.

<figure class="dg">
<svg viewBox="0 0 520 212" role="img" aria-label="TimesFM patch shapes. A 512-point context is cut into 16 input patches of 32 points. A decoder-only transformer reads them and predicts output patches of 128 points, four times longer, so four output tokens cover a 512-step horizon. The first four input patches, 128 points, correspond to the first output patch.">
<defs><marker id="n619c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">TimesFM: 32 points in, 128 points out</text>
<text class="s m" x="20" y="44">context: 512 points</text>
<rect class="bxa" x="20" y="52" width="20" height="20"/><rect class="bxa" x="40" y="52" width="20" height="20"/><rect class="bxa" x="60" y="52" width="20" height="20"/><rect class="bxa" x="80" y="52" width="20" height="20"/><rect class="bx" x="100" y="52" width="20" height="20"/><rect class="bx" x="120" y="52" width="20" height="20"/><rect class="bx" x="140" y="52" width="20" height="20"/><rect class="bx" x="160" y="52" width="20" height="20"/><rect class="bx" x="180" y="52" width="20" height="20"/><rect class="bx" x="200" y="52" width="20" height="20"/><rect class="bx" x="220" y="52" width="20" height="20"/><rect class="bx" x="240" y="52" width="20" height="20"/><rect class="bx" x="260" y="52" width="20" height="20"/><rect class="bx" x="280" y="52" width="20" height="20"/><rect class="bx" x="300" y="52" width="20" height="20"/><rect class="bx" x="320" y="52" width="20" height="20"/>
<text class="s m" x="20" y="90">16 input patches × 32 points</text>
<path class="ln" d="M180,94 V108" marker-end="url(#n619c)"/>
<rect class="bx" x="95" y="110" width="170" height="26"/>
<text class="s" x="180" y="127" text-anchor="middle">decoder-only transformer</text>
<path class="ln" d="M180,136 V150" marker-end="url(#n619c)"/>
<rect class="bxa" x="20" y="152" width="80" height="20"/><text class="s mono" x="60" y="167" text-anchor="middle">128</text>
<rect class="bx" x="100" y="152" width="80" height="20"/><text class="s mono" x="140" y="167" text-anchor="middle">128</text>
<rect class="bx" x="180" y="152" width="80" height="20"/><text class="s mono" x="220" y="167" text-anchor="middle">128</text>
<rect class="bx" x="260" y="152" width="80" height="20"/><text class="s mono" x="300" y="167" text-anchor="middle">128</text>
<text class="s m" x="20" y="192">4 output patches × 128 points = 512-step horizon, 4 decode steps</text>
</svg>
<figcaption>TimesFM's tokenizer is the patch. A 512-point context is 16 input tokens of 32 points; one output token covers 128 points, so long horizons need few decode steps. The highlighted four input patches (128 points) line up with the first output patch.</figcaption>
</figure>

The v1 model is 200M parameters, 20 layers, 16 heads, model dimension 1280, pretrained on O(100B) time points, and takes 2 days on 16 TPUv5e cores. Google's blog states the same scale and the same claim: zero-shot TimesFM is better than most statistical methods such as ARIMA and ETS and can match or beat supervised deep models like DeepAR and PatchTST ([Google Research blog](https://research.google/blog/a-decoder-only-foundation-model-for-time-series-forecasting/)). The paper is more careful: on the Darts benchmarks ARIMA is within significance of TimesFM because those datasets contain one series each.

The later checkpoints move in two directions: **TimesFM 2.0** is 500M parameters with 2048 context; **TimesFM 2.5** goes back to 200M, raises context to 16k, supports a 1k horizon with an optional 30M quantile head, and drops the frequency indicator ([google-research/timesfm README](https://github.com/google-research/timesfm)). TimesFM 2.5 weights are Apache-2.0; TimesFM 3.0 weights (2026) are non-commercial while the code stays Apache-2.0.

**Moirai** takes patching further ([Moirai, arXiv:2402.02592](https://arxiv.org/abs/2402.02592)). Instead of one patch length, it learns five input and output projections for patch sizes 8, 16, 32, 64 and 128, and picks one heuristically by frequency: yearly and quarterly use 8; monthly can use 8, 16 or 32; hourly 32 or 64; minute-level 32, 64 or 128. Small patches for low frequency, large patches for high frequency.

## Route 3 — variate and group tokens

Patching answers "what is one series's token". The next question is "what is one *dataset's* token".

**Moirai's any-variate attention** flattens every variate into a single sequence. To keep the model from confusing variates, it uses rotary position embeddings on the time axis and a learned binary attention bias on the variate axis. The result is permutation-equivariant in variate order and works for an arbitrary number of variates. The output head is a mixture of parametric distributions (Student-t among them), not a quantile grid.

**Chronos-2's group attention** alternates two attention layers in every block: *time attention* mixes patches inside one series, *group attention* mixes all series of a group at the same patch index. A group can be the variates of a multivariate series, a target plus its covariates, or a set of related series. The model is encoder-only, follows the T5 encoder, and is 120M parameters. It predicts 21 quantiles (0.01 to 0.99), supports 8192 context and 1024 prediction steps, and runs more than 300 forecasts per second on one A10G ([Chronos-2, arXiv:2510.15821](https://arxiv.org/abs/2510.15821), [amazon/chronos-2 card](https://huggingface.co/amazon/chronos-2)).

<figure class="dg">
<svg viewBox="0 0 500 350" role="img" aria-label="Three tokenization routes. Value tokens map each of four observations to one bin id, so four points become four tokens. Patch tokens group four observations each, so eight points become two vectors. Variate tokens flatten three variates, each with three patches, into one sequence of nine tokens that carry a variate id.">
<defs><marker id="n619a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three ways to make a series into tokens</text>
<text class="s ac" x="20" y="52">1 · value tokens (Chronos)</text>
<rect class="bx" x="20" y="62" width="34" height="26"/><text class="s mono" x="37" y="80" text-anchor="middle">3.0</text>
<rect class="bx" x="54" y="62" width="34" height="26"/><text class="s mono" x="71" y="80" text-anchor="middle">4.2</text>
<rect class="bx" x="88" y="62" width="34" height="26"/><text class="s mono" x="105" y="80" text-anchor="middle">5.1</text>
<rect class="bx" x="122" y="62" width="34" height="26"/><text class="s mono" x="139" y="80" text-anchor="middle">4.8</text>
<path class="ln" d="M88,88 V104" marker-end="url(#n619a)"/>
<rect class="bxa" x="20" y="106" width="44" height="26"/><text class="s mono" x="42" y="124" text-anchor="middle">t1</text>
<rect class="bxa" x="64" y="106" width="44" height="26"/><text class="s mono" x="86" y="124" text-anchor="middle">t2</text>
<rect class="bxa" x="108" y="106" width="44" height="26"/><text class="s mono" x="130" y="124" text-anchor="middle">t3</text>
<rect class="bxa" x="152" y="106" width="44" height="26"/><text class="s mono" x="174" y="124" text-anchor="middle">t4</text>
<text class="s m" x="230" y="80">one token per point:</text>
<text class="s m" x="230" y="98">length stays the same</text>
<text class="s m" x="230" y="124">vocabulary is fixed</text>
<text class="s ac" x="20" y="162">2 · patch tokens (TimesFM, Moirai, Chronos-2)</text>
<rect class="bx" x="20" y="172" width="28" height="24"/><rect class="bx" x="48" y="172" width="28" height="24"/><rect class="bx" x="76" y="172" width="28" height="24"/><rect class="bx" x="104" y="172" width="28" height="24"/>
<rect class="bx" x="140" y="172" width="28" height="24"/><rect class="bx" x="168" y="172" width="28" height="24"/><rect class="bx" x="196" y="172" width="28" height="24"/><rect class="bx" x="224" y="172" width="28" height="24"/>
<path class="ln" d="M76,196 V212" marker-end="url(#n619a)"/>
<path class="ln" d="M196,196 V212" marker-end="url(#n619a)"/>
<rect class="bxa" x="20" y="214" width="112" height="26"/><text class="s" x="76" y="232" text-anchor="middle">vector for patch 1</text>
<rect class="bxa" x="140" y="214" width="112" height="26"/><text class="s" x="196" y="232" text-anchor="middle">vector for patch 2</text>
<text class="s m" x="290" y="190">one token per patch:</text>
<text class="s m" x="290" y="208">length drops by</text>
<text class="s m" x="290" y="226">the patch length</text>
<text class="s ac" x="20" y="272">3 · variate tokens (Moirai, Chronos-2)</text>
<text class="s mono m" x="20" y="294">v0</text>
<rect class="bx" x="48" y="278" width="40" height="20"/><rect class="bx" x="88" y="278" width="40" height="20"/><rect class="bx" x="128" y="278" width="40" height="20"/>
<text class="s mono m" x="20" y="320">v1</text>
<rect class="bx" x="48" y="304" width="40" height="20"/><rect class="bx" x="88" y="304" width="40" height="20"/><rect class="bx" x="128" y="304" width="40" height="20"/>
<path class="ln" d="M180,300 H208" marker-end="url(#n619a)"/>
<rect class="bxa" x="212" y="278" width="252" height="46"/>
<text class="s mono" x="338" y="296" text-anchor="middle">v0p1 v0p2 v0p3 v1p1 v1p2 v1p3</text>
<text class="s m" x="338" y="314" text-anchor="middle">one sequence, variate id keeps them apart</text>
</svg>
<figcaption>Same series, three tokenizers: one token per value, one token per patch, or one sequence over all variates.</figcaption>
</figure>

## The model families, one by one

### Chronos (Amazon)

| Version | Date | Backbone | Token unit | Head / loss | Context | Horizon | Params |
|---|---|---|---|---|---|---|---|
| Chronos | Mar 2024 | T5 encoder-decoder | value | categorical, cross-entropy | 512 | 64 | 20M–710M |
| Chronos-Bolt | Nov 2024 | T5 encoder-decoder | patch | direct quantiles | 2048 | 64 | 9M–205M |
| Chronos-2 | Oct 2025 | encoder-only (T5-like) | patch + group | 21 quantiles, pinball | 8192 | 1024 | 120M |
| Chronos-3 | Dec 2026 | encoder-only | patch | 103 quantiles | 32k | flexible | 25M–1.5B |

Chronos's own evaluation is the template for every later claim. It uses 42 datasets. Benchmark I contains 15 datasets seen during training: there Chronos clearly beats classical local models (AutoETS, AutoARIMA), task-specific deep models (PatchTST, DeepAR) and other pretrained models. Benchmark II contains 27 datasets not seen during training: there the claim is *comparable and occasionally superior* zero-shot performance, not dominance. Fine-tuning Chronos-Small on each dataset then made it the best model on average.

Chronos-2 generalizes the unit and the head: multivariate targets, past-only and known-future covariates, categorical covariates, 21 quantiles, and group attention for cross-learning. The paper reports state-of-the-art among pretrained models on fev-bench, GIFT-Eval and Chronos Benchmark II, and is explicit that its training corpus overlaps the *training* portions of some GIFT-Eval datasets, though not the test portions. Chronos-3 (Dec 2026) adds text steering and a 32k context; its weights are the current frontier of the family.

### TimesFM (Google Research)

| Version | Date | Params | Context | Notes |
|---|---|---|---|---|
| TimesFM 1.0 | Oct 2023 / ICML 2024 | 200M | 512 | input patch 32, output patch 128, decoder-only |
| TimesFM 2.0 | Jan 2025 | 500M | 2048 | larger, longer context |
| TimesFM 2.5 | Sep 2025 | 200M | 16k | 1k horizon, optional 30M quantile head, no frequency indicator |
| TimesFM 3.0 | Aug 2026 | up to 330M | 15,360 | native multivariate and covariates, non-commercial weights |

TimesFM is the cleanest example of "patching is the tokenizer". The paper's ablations show input patch length 16 or 32 is best on Monash, that a longer output patch helps long-horizon accuracy, and that synthetic data matters most for under-represented frequencies (15-minute data, quarterly, yearly). It is also shipped inside Google products (BigQuery ML, Sheets), which is a reminder that a TSFM is a product surface, not only a checkpoint.

### Moirai (Salesforce)

| Version | Date | Params | Backbone | Patch | Head | Pretraining data |
|---|---|---|---|---|---|---|
| Moirai 1.0 | Feb 2024 | 14M / 91M / 311M | masked encoder | multi 8–128 | mixture distribution | LOTSA, 27.6B observations, 9 domains |
| Moirai 1.1 | Jun 2024 | same | masked encoder | multi | mixture | same + low-frequency improvements |
| Moirai-MoE | Oct 2024 | sparse MoE | masked encoder | multi | mixture | LOTSA |
| Moirai 2.0 | Aug–Nov 2025 | ~10M (30× smaller than 1.0-Large) | decoder-only | single | 9 quantiles, pinball | 36M series, ~295B observations |

Moirai 1.x is the "everything" model: any frequency, any number of variates, a flexible distribution, and a 27.6B-observation corpus (231B if you count variates). Its license is CC-BY-NC-4.0, which matters for production use. Moirai 2.0 is the retrenchment: the authors report that the mixture distribution and multi-patch design were not paying for their complexity, so they switched to a decoder-only model with a single patch, quantile loss and multi-token prediction. It is univariate only. On GIFT-Eval at release it ranked in the top five pretrained models, and larger variants did *not* beat the small one ([Moirai 2.0, arXiv:2511.11698](https://arxiv.org/abs/2511.11698)).

## What they are trained on

| Model | Data | Size |
|---|---|---|
| TimesFM 1.0 | Google Trends, Wikipedia pageviews, public series, synthetic | O(100B) time points |
| Chronos-Bolt | public series + synthetic | nearly 100B observations |
| Moirai 1.x | LOTSA: 9 domains | 27.6B observations (231B with variates) |
| GIFT-Eval pretraining set | 71 univariate + 17 multivariate datasets | 230B data points |
| Chronos-2 | Chronos + GIFT-Eval subsets + synthetic | not stated as one number |
| Moirai 2.0 | GIFT-Eval, Chronos data, KernelSynth, internal | 36M series, ~295B observations |

Two things stand out. First, **synthetic data is not optional**. Chronos uses Gaussian processes (KernelSynth); Chronos-2 imposes multivariate structure on univariate generators ("multivariatizers"); TimesFM mixes 80% real and 20% synthetic. Synthetic data teaches shapes and frequencies that the real corpus lacks. Second, **pretraining corpora are still small and leaky compared to language**. The whole public time-series commons is a few hundred billion points, and every benchmark risks sharing domains, sources, or exact series with some model's training data. GIFT-Eval publishes a deliberately non-leaking pretraining set for this reason, and fev-bench reports a leakage percentage per model.

## How they are evaluated

**Metrics.** Point forecasts use MASE: mean absolute error divided by the in-sample seasonal-naive error. Probabilistic forecasts use CRPS, or its weighted quantile cousin WQL, or the scaled quantile loss SQL used by fev-bench. Scores are usually normalized against seasonal naive so that 1.0 means "no better than repeating last season".

**GIFT-Eval** ([arXiv:2410.10393](https://arxiv.org/abs/2410.10393)) is the common leaderboard: 23 datasets, 144,246 series, 177 million data points, seven domains, ten frequencies, 97 evaluation tasks, and 17 baselines (5 statistical, 8 deep, 4 pretrained). Its first release is a useful cold shower:

- PatchTST, a supervised model trained per dataset, had the best average scores; Moirai-Large was second.
- Foundation models still beat statistical and deep models in most domains, but not in Web/CloudOps or Transport, the lumpiest and least trend-driven domains.
- Scaling was not consistent: larger TSFMs did not reliably win.

Later leaderboard editions (Chronos-2, TimesFM-2.5, TiRex, TabPFN-TS) improved on that, which is exactly why a leaderboard is a moving target rather than a fact.

**fev-bench** ([arXiv:2509.26468](https://arxiv.org/abs/2509.26468)) fixes the statistical rigor problem: 100 tasks across seven domains, 46 with covariates, bootstrap confidence intervals, and two aggregates, win rate and skill score. Its 2025 table for probabilistic forecasting:

| Model | Win rate (%) | Skill score (%) | Median runtime / 100 series (s) | Leakage (%) |
|---|---:|---:|---:|---:|
| Chronos-2 | 91.4 | 47.3 | 0.8 | 0 |
| TiRex | 83.3 | 42.6 | 0.2 | 1 |
| TimesFM-2.5 | 79.6 | 42.2 | 1.9 | 10 |
| FlowState | 73.3 | 39.9 | 2.3 | 8 |
| Toto-1.0 | 72.4 | 40.8 | 22.3 | 8 |
| TabPFN-TS | 69.7 | 41.5 | 109.4 | 0 |
| Moirai-2.0 | 67.4 | 39.3 | 0.4 | 28 |
| Chronos-Bolt | 67.0 | 38.9 | 0.3 | 0 |
| TFT | 51.4 | 32.2 | 828.8 | 0 |
| Statistical ensemble | 45.5 | 20.7 | 146.9 | 0 |
| Seasonal Naive | 19.6 | 0.0 | 0.5 | 0 |

Read the leakage column before the ranking. TimesFM-2.5 overlaps 10% of tasks and Moirai-2.0 28%; fev-bench imputes those results with Chronos-Bolt's scores, and says the ranking survives dropping leaky tasks (Moirai-2.0 excepted). With that caveat, the paper's conclusion is blunt: every pretrained model in its set is substantially more accurate and faster than the best statistical and task-specific models (TFT and the SCUM ensemble).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Win rate on fev-bench probabilistic forecasting, from the 2025 paper: Chronos-2 91.4 percent, TiRex 83.3, TimesFM-2.5 79.6, Moirai-2.0 67.4, Chronos-Bolt 67.0, statistical ensemble 45.5, seasonal naive 19.6.">
<text class="h" x="20" y="22">fev-bench average win rate (%)</text>
<text class="s m" x="20" y="40">100 tasks, SQL metric, 2025 paper</text>
<text class="s" x="180" y="70" text-anchor="end">Chronos-2</text><rect class="bxo" x="190" y="58" width="256" height="16"/><text class="s" x="450" y="70">91.4</text>
<text class="s" x="180" y="96" text-anchor="end">TiRex</text><rect class="bx" x="190" y="84" width="233" height="16"/><text class="s" x="427" y="96">83.3</text>
<text class="s" x="180" y="122" text-anchor="end">TimesFM-2.5</text><rect class="bx" x="190" y="110" width="223" height="16"/><text class="s" x="417" y="122">79.6</text>
<text class="s" x="180" y="148" text-anchor="end">Moirai-2.0</text><rect class="bx" x="190" y="136" width="189" height="16"/><text class="s" x="383" y="148">67.4</text>
<text class="s" x="180" y="174" text-anchor="end">Chronos-Bolt</text><rect class="bx" x="190" y="162" width="188" height="16"/><text class="s" x="382" y="174">67.0</text>
<text class="s" x="180" y="200" text-anchor="end">Stat. ensemble</text><rect class="bxw" x="190" y="188" width="127" height="16"/><text class="s" x="321" y="200">45.5</text>
<text class="s" x="180" y="226" text-anchor="end">Seasonal Naive</text><rect class="bxw" x="190" y="214" width="55" height="16"/><text class="s" x="249" y="226">19.6</text>
<line class="gr" x1="190" y1="46" x2="190" y2="240"/>
<text class="s wa" x="20" y="268">Leakage: TimesFM-2.5 10%, Moirai-2.0 28%, TiRex 1%,</text>
<text class="s wa" x="20" y="286">Chronos-2 and Chronos-Bolt 0%. Read with that in mind.</text>
<text class="s m" x="20" y="314">Skill score (vs Seasonal Naive): Chronos-2 47.3, stat. ensemble 20.7.</text>
</svg>
<figcaption>Pretrained models lead on fev-bench, but two of them overlap the benchmark's tasks, and the gaps between the leaders are inside confidence intervals except for Chronos-2.</figcaption>
</figure>

**Calibration** is a separate axis ([arXiv:2510.16060](https://arxiv.org/abs/2510.16060)): five recent TSFMs were better calibrated than competitive baselines and were not systematically over- or under-confident, unlike many deep forecasters.

## When they beat classical models

There is no single answer, but the evidence is consistent across benchmarks and papers.

**They win when**

- You have many short, heterogeneous series and need one model for all of them. This is the original selling point: no per-series fitting, no manual order selection, one artifact to serve.
- You need covariates or multivariate structure. Chronos-2 gains 47.0% vs 40.9% skill with covariates on the 42 covariate tasks of fev-bench; TabPFN-TS gains 42.5% vs 34.1%.
- You need a predictive distribution. Quantiles come out of the box (Chronos-2: 21 levels; TimesFM 2.5: 9 plus a mean; Moirai 1.x: a mixture).
- The series is "stable or trend-driven" and resembles pretraining data.
- You are cold-starting: a new product, store, or sensor with little history.
- You care about wall-clock at scale: on fev-bench's protocol, Chronos-2 takes 0.8 s per 100 series versus 146.9 s for the statistical ensemble (different hardware, but the direction is clear).
- You want a strong zero-effort baseline before you build anything.

**They lose or tie when**

- A single long series has strong, clean seasonality. In a 2026 simulation study on known processes with at least four seasonal cycles, automatic ARIMA was 21–24% more accurate than TimesFM-3 ([arXiv:2610.00589](https://arxiv.org/abs/2610.00589)). The same study found neither family dominates: TimesFM-3's worst case was 1.31× the best method, while every classical method was at least 2.2× worse somewhere.
- The domain is volatile or sparse. A 2025 XAI study found gradient boosting consistently beat Chronos on power and car-parts data, while foundation models did better on stable, trend-driven finance series ([arXiv:2508.20437](https://arxiv.org/abs/2508.20437)).
- The data is financial returns. Off-the-shelf TSFMs "generally perform poorly" on daily excess returns, and do not consistently beat strong benchmarks even after fine-tuning or finance-native pretraining ([arXiv:2511.18578](https://arxiv.org/abs/2511.18578)). Forecasts can collapse to nearly flat lines when the target is hard to predict ([arXiv:2608.14106](https://arxiv.org/abs/2608.14106)).
- Demand is intermittent. On intermittent series TimesFM-3 showed no advantage over simple benchmarks built from history (2610.00589).
- The horizon is long. Moirai 2.0 documents weaker performance as the horizon grows (2511.11698), and TimesFM's paper is explicit that its long-horizon gains depend on the longer output patch.
- The frequency is noisy and irregular. TSFMs matched statistical approaches on bounded periods with high sampling rates but degraded with longer periods, more noise, lower sampling rates and more complex shapes ([arXiv:2501.00889](https://arxiv.org/abs/2501.00889)).
- The domain is far from pretraining data. Transport and Web/CloudOps were the two GIFT-Eval domains where foundation models did not lead.
- You are CPU-only, need interpretability, or cannot accept the license. Moirai 1.x/2.0 weights are CC-BY-NC-4.0, and TimesFM 3.0 weights are non-commercial.

The practical summary is: **a TSFM is a strong default baseline, not a replacement for the baseline**. Run seasonal naive, ETS, ARIMA/Theta and a GBDT on lag features, then a TSFM, on the same rolling-origin folds. Keep the winner.

## A working recipe

1. **Fix the evaluation first.** Rolling origin, one forecast per origin, same horizon for every model, MASE and CRPS, and the seasonal-naive score printed next to every result.
2. **Check leakage.** Is your dataset plausibly in a pretraining corpus? GIFT-Eval-style pretrain sets and fev-bench's leakage column exist for this.
3. **Normalize and clean.** TSFMs are trained on scaled series, but they still expect a sensible scale, a regular timestamp index, and explicit missing-value handling.
4. **Start zero-shot.** One line of inference beats a week of feature engineering as a first number.
5. **Add the classical four.** Seasonal naive, ETS, ARIMA, Theta (statsforecast does all of them fast).
6. **Add a GBDT on lag/rolling/calendar features.** It is still the model to beat on tabular-style forecasting.
7. **Then decide.** If the TSFM wins on your metric and horizon, keep it; if it ties, prefer the cheaper one; if it loses, look at why (domain shift, horizon, intermittency) before tuning.
8. **Fine-tune or ensemble last**, not first. Chronos's own paper shows fine-tuning flips a middle-of-the-pack zero-shot model into the best on average.

## Key facts

- Chronos tokenizes values: mean-scale, 4096 uniform bins over [-15, 15], cross-entropy, autoregressive sampling. Context 512, horizon 64.
- Chronos-Bolt, TimesFM, Moirai, Chronos-2 tokenize patches instead: a patch of P points becomes one vector, cutting sequence length by P.
- TimesFM v1 is 200M parameters, O(100B) points, input patch 32, output patch 128. TimesFM 2.5 is 200M with 16k context and a 1k horizon.
- Moirai 1.x is a masked encoder with multi-patch sizes 8–128 and any-variate attention, trained on LOTSA's 27.6B observations. Moirai 2.0 is decoder-only, quantile-based, and 30× smaller than 1.0-Large.
- Chronos-2 is 120M parameters, encoder-only, with group attention, 21 quantiles, 8192 context and 1024 horizon.
- GIFT-Eval: 23 datasets, 144,246 series, 177M points, 97 tasks. fev-bench: 100 tasks, 46 with covariates, bootstrap CIs.
- On fev-bench (2025), Chronos-2 leads at 91.4% win rate; the statistical ensemble scores 45.5% and seasonal naive 19.6%.
- They beat classical models on many short heterogeneous series, covariates and quantiles; classical models still win on some single long seasonal series, sparse/volatile data, finance, intermittent demand and long horizons.

## Sources

1. **Chronos: Learning the Language of Time Series** (Ansari et al., 2024) — [arXiv:2403.07815](https://arxiv.org/abs/2403.07815). "Chronos tokenizes time series values using scaling and quantization into a fixed vocabulary and trains existing transformer-based language model architectures on these tokenized time series via the cross-entropy loss." Vocabulary 4096 including special tokens, bins in [-15, 15], context 512, prediction 64, T5 20M–710M, 42 datasets (15 in-domain, 27 zero-shot).
2. **A decoder-only foundation model for time-series forecasting** (Das et al., 2024) — [arXiv:2310.10688](https://arxiv.org/abs/2310.10688). "200M parameters" and "O(100B) timepoints"; input patch 32, output patch 128, context 512, 20 layers, 16 heads, d=1280.
3. **Unified Training of Universal Time Series Forecasting Transformers** (Woo et al., 2024) — [arXiv:2402.02592](https://arxiv.org/abs/2402.02592). LOTSA "27,646,462,733 observations" across nine domains; Moirai Small/Base/Large 14M/91M/311M; multi patch sizes 8–128; any-variate attention; mixture distribution.
4. **GIFT-Eval** (Aksu et al., 2024) — [arXiv:2410.10393](https://arxiv.org/abs/2410.10393). "23 datasets over 144,000 time series and 177 million data points, spanning seven domains, 10 frequencies"; MASE and CRPS normalized by seasonal naive; PatchTST best average, Moirai Large second; FMs not leading in Web/CloudOps and Transport.
5. **fev-bench** (Shchur et al., 2025) — [arXiv:2509.26468](https://arxiv.org/abs/2509.26468). "100 forecasting tasks across seven domains, including 46 with covariates"; win rates and skill scores with bootstrap CIs; Table 4 numbers; leakage percentages.
6. **Chronos-2: From Univariate to Universal Forecasting** (Ansari et al., 2025) — [arXiv:2510.15821](https://arxiv.org/abs/2510.15821). Group attention across series and covariates; encoder-only; 120M parameters; 21 quantiles; 8192 context, 1024 prediction; explicit GIFT-Eval overlap caveat.
7. **Moirai 2.0: When Less Is More** (Li et al., 2025) — [arXiv:2511.11698](https://arxiv.org/abs/2511.11698). Decoder-only, quantile loss, 36M series and ~295B observations, 30× smaller and 2× faster than Moirai 1.0-Large, univariate only, top-5 GIFT-Eval at release.
8. **Moirai-MoE** (Liu et al., 2024) — [arXiv:2410.10469](https://arxiv.org/abs/2410.10469).
9. **Foundation Models for Time Series: A Survey** (2025) — [arXiv:2504.04011](https://arxiv.org/abs/2504.04011). Taxonomy: encoder-only / decoder-only / hybrid, patch vs non-patch, probabilistic vs deterministic, univariate vs multivariate.
10. **The language of time** (2025) — [arXiv:2507.00078](https://arxiv.org/abs/2507.00078). Argues continuous patches can be quantized into a discrete vocabulary whose statistics match natural language.
11. **On the Opportunities and Risks of Foundation Models** (Bommasani et al., 2021) — [arXiv:2108.07258](https://arxiv.org/abs/2108.07258). The definition of "foundation model".
12. **Lag-Llama** (Rasul et al., 2023) — [arXiv:2310.08278](https://arxiv.org/abs/2310.08278). Decoder-only, lag covariates, distribution head.
13. **TimeGPT-1** (Garza & Mergenthaler-Canseco, 2023) — [arXiv:2310.03589](https://arxiv.org/abs/2310.03589).
14. **TiRex** (Auer et al., 2025) — [arXiv:2505.23719](https://arxiv.org/abs/2505.23719). xLSTM-based zero-shot forecaster.
15. **Transformers and Their Roles as Time Series Foundation Models** (2025) — [arXiv:2502.03383](https://arxiv.org/abs/2502.03383). Approximation and generalization analysis.
16. **Beyond Accuracy: Are Time Series Foundation Models Well-Calibrated?** (2025) — [arXiv:2510.16060](https://arxiv.org/abs/2510.16060).
17. **Forecast Collapse in Time-Series Foundation Models** (2026) — [arXiv:2608.14106](https://arxiv.org/abs/2608.14106).
18. **Re(Visiting) Time Series Foundation Models in Finance** (2025) — [arXiv:2511.18578](https://arxiv.org/abs/2511.18578).
19. **Foundation or Formula? A Simulation-Based Comparison of Google's TimesFM-3 and Classical Time-Series Models** (2026) — [arXiv:2610.00589](https://arxiv.org/abs/2610.00589).
20. **On Identifying Why and When Foundation Models Perform Well on Time-Series Forecasting** (2025) — [arXiv:2508.20437](https://arxiv.org/abs/2508.20437).
21. **Evaluating Time Series Foundation Models on Noisy Periodic Time Series** (2025) — [arXiv:2501.00889](https://arxiv.org/abs/2501.00889).
22. **Chronos-Bolt model cards** — [amazon/chronos-bolt-base](https://huggingface.co/amazon/chronos-bolt-base), [amazon/chronos-2](https://huggingface.co/amazon/chronos-2). 250× faster, 20× more memory-efficient, nearly 100B observations, 9M–205M parameters; Chronos-2 120M, 8192 context, 1024 horizon, 300+ forecasts/s on an A10G.
23. **TimesFM repository and model card** — [google-research/timesfm](https://github.com/google-research/timesfm), [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch). TimesFM 2.5: 200M parameters, 16k context, 1k horizon, 30M quantile head; 2.0: 500M, 2048 context.
24. **Chronos repository** — [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting). Chronos-2 release 20 Oct 2025; Chronos-Bolt 26 Nov 2024; Chronos-3 6 Dec 2026.
25. **Uni2TS repository** — [SalesforceAIResearch/uni2ts](https://github.com/SalesforceAIResearch/uni2ts). Moirai 1.1 June 2024, Moirai-MoE Oct 2024, Moirai 2.0 Aug 2025.
26. **Google Research blog** — [A decoder-only foundation model for time-series forecasting](https://research.google/blog/a-decoder-only-foundation-model-for-time-series-forecasting/). 100B time points, 200M parameters, patch as token, input 32 / output 128.
27. **Amazon Science blog** — [Introducing Chronos-2: from univariate to universal forecasting](https://www.amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting). Group attention, multivariate and covariate forecasting, cross-learning.
