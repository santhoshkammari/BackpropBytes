# 434 — Time-series deep learning

**Part:** 11 Retrieval, Search & Generative Models > Applied Domains
**Status:** done
**Method:** Search → deep-read sources → source notes → report

A time series is a sequence where order is the only thing you can trust: the points are not exchangeable, and tomorrow depends on today. Deep learning arrived late here, compared with vision and language, for honest reasons: the per-series datasets are small, the signal is noisy, and a one-line seasonal baseline is annoyingly strong. What changed in the last decade is scale in the number of *related* series — one model can now learn from millions of them at once. This note follows the deep-dive list from forecasting foundations to foundation models, and ends with an energy-forecasting case study.

```mermaid
flowchart TB
  T["Time series"] --> C["Convolutional<br/>TCN · WaveNet"]
  T --> R["Recurrent / state space<br/>DeepAR · S4 · Mamba · xLSTM"]
  T --> A["Transformer<br/>Informer · PatchTST · iTransformer"]
  T --> L["Linear / MLP<br/>DLinear · TSMixer · N-BEATS"]
  T --> F["Foundation model<br/>TimesFM · Chronos · Moirai · TiRex"]
```

## 1. Forecasting foundations

### The problem

Given a history $y_1 \dots y_T$, past-only covariates $x^p$, and known-future covariates $x^f$ (calendar, holidays, planned events), learn

$$f: (y_{T-L+1 \dots T},\ x) \;\to\; y_{T+1 \dots T+H}.$$

Two decisions structure everything:

- **The window.** Lookback $L$ and horizon $H$. Training pairs are every slice of the history, `X = y[i:i+L]`, `Y = y[i+L:i+L+H]`. You never shuffle across time, and the scaler is fitted on the training span only.
- **Multi-step strategy.** *Recursive*: a one-step model fed its own predictions, so errors compound. *Direct*: one model per horizon, or one model that emits all $H$ steps at once (seq2seq, generative decoders). *Hybrid*: direct for the near horizon, recursive beyond it.

Every deep model is compared against the same baselines (Hyndman & Athanasopoulos, [fpp3](https://otexts.com/fpp3/)):

- **Naive**: the last value.
- **Seasonal naive**: the value one season ago (same hour yesterday, same hour last week).
- **ETS** (exponential smoothing) and **ARIMA**: still strong on short, single series.

Any neural model must beat these before it earns a GPU.

### Metrics

- **MAE / RMSE**: same units as the target; RMSE punishes big misses.
- **MAPE**: explodes when $y \approx 0$ and is asymmetric; avoid it for load near zero.
- **MASE**: $\mathrm{mean}(|e_j|) \big/ \mathrm{mean}(|y_t - y_{t-m}|)$ with the denominator computed on the training data. It is scale-free, and MASE < 1 means you beat the seasonal naive forecast ([fpp3 accuracy](https://otexts.com/fpp3/accuracy.html)).
- **Quantile (pinball) score** for a forecast $\hat q_\tau$ at level $\tau$:
  $\mathrm{QS}_\tau = 2\big(\tau \max(y-\hat q_\tau, 0) + (1-\tau)\max(\hat q_\tau-y, 0)\big)$.
- **CRPS**: a proper score for the whole predictive distribution, in the target's units (section 7).
- **Winkler / interval score**: interval width plus a penalty when the truth falls outside.

### Backtesting

Rolling origin (walk-forward): train up to $T$, forecast $H$ steps, score, slide the origin to $T+H$ (or $T+1$), optionally refit, repeat. Report per horizon, per series and per season. Never split at random: a random split leaks the future into the past and makes every model look great.

```mermaid
sequenceDiagram
  participant D as Data
  participant M as Model
  participant S as Score
  D->>M: train on t ≤ T
  M->>S: forecast T+1 … T+H
  S->>S: MASE · pinball · CRPS
  S->>D: slide the origin by H and repeat
```

### Preprocessing

Log or square root for variance stabilization, differencing for trends, **instance normalization** (subtract the window mean, divide by its std) so the model sees shape rather than level, calendar features, and scaling fitted on train only. Decomposition into trend and seasonal parts is both a preprocessing step and, in Autoformer and FEDformer, a layer inside the network.

## 2. Temporal convolutions

The 1D causal convolution with dilation $d$ is

$$(w * x)_t = \sum_{i=0}^{k-1} w_i \, x_{t - d\cdot i}.$$

With $d=1$ it is a moving filter; with $d>1$ it skips. Padding only on the left keeps causality: output $t$ never sees input $t+1$ or later.

**Receptive field.** With $L$ layers, kernel $k$ and dilations $d_1 \dots d_L$:

$$\mathrm{RF} = 1 + (k-1)\sum_{j=1}^{L} d_j.$$

Choose $d_j = 2^j$ and $\mathrm{RF} = 1 + (k-1)(2^L - 1)$: exponential in depth while the parameter count stays $O(kL)$.

**TCN** (Bai, Kolter & Koltun, [arXiv 1803.01271](https://arxiv.org/abs/1803.01271)) packages this into a block: dilated causal conv → weight norm → ReLU → dropout, twice, with a residual add and an optional 1×1 downsample on the shortcut. The paper compared TCNs against LSTM/GRU on sequence-modeling benchmarks and found them competitive or better, with the big practical win that convolutions parallelize over time while recurrent nets cannot.

Why convolution fits time series: local patterns (level shifts, spikes, periodic shapes) are exactly what a filter detects, and causality is built in. Why it is not enough: the span is fixed by depth × dilation, there is no content-based selection, and a long-range dependency (a holiday, a regime change) has to be reached through many layers. That gap is what attention and state-space models fill.

## 3. WaveNet

WaveNet (van den Oord et al., [arXiv 1609.03499](https://arxiv.org/abs/1609.03499)) was built to generate raw audio, one sample at a time:

$$p(x) = \prod_t p(x_t \mid x_{<t}).$$

Three ideas made it work:

1. **μ-law companding + a 256-way softmax** instead of regressing the raw amplitude. The output is a categorical distribution over 256 levels, which is much easier to model than a 16-bit integer.
2. **Gated activation**: $z = \tanh(W_f * x) \odot \sigma(W_g * x)$. Two filters, one squashed by tanh and one by a sigmoid that acts as a learned gate (the block diagram below).
3. **Dilated causal convolutions with dilation cycles 1, 2, 4 … 512, repeated 3 times** (30 layers, kernel 2). Receptive field: $1 + 3\cdot(1+2+\dots+512) = 3{,}070$ samples, about **0.19 s at 16 kHz**.

Residual and skip connections let the deep stack train; conditioning (a speaker embedding, or an upsampled mel spectrogram for text-to-speech) is injected by adding a projected bias at every layer. Generation is inherently sequential, which is why follow-up work on parallel sampling and fast vocoders mattered.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="One WaveNet layer: the input goes through a dilated causal convolution, splits into tanh and sigmoid branches, the two are multiplied, passed through a 1 by 1 convolution, and leave as a residual and a skip output.">
<defs><marker id="p434g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">WaveNet block: gated activation</text>
<rect class="bxa" x="160" y="38" width="160" height="30" rx="5"/>
<text class="mono" x="240" y="58" text-anchor="middle">x (t)</text>
<path class="ln" d="M240,68 V92" marker-end="url(#p434g)"/>
<rect class="bx" x="110" y="94" width="260" height="30" rx="5"/>
<text class="mono" x="240" y="114" text-anchor="middle">dilated causal conv (d)</text>
<path class="ln" d="M240,124 V140"/>
<path class="ln" d="M125,140 H355"/>
<path class="ln" d="M125,140 V148" marker-end="url(#p434g)"/>
<path class="ln" d="M355,140 V148" marker-end="url(#p434g)"/>
<rect class="bx" x="65" y="150" width="120" height="30" rx="5"/>
<text class="mono" x="125" y="170" text-anchor="middle">tanh</text>
<rect class="bx" x="295" y="150" width="120" height="30" rx="5"/>
<text class="mono" x="355" y="170" text-anchor="middle">sigmoid</text>
<path class="ln" d="M125,180 V202 H224" marker-end="url(#p434g)"/>
<path class="ln" d="M355,180 V202 H256" marker-end="url(#p434g)"/>
<circle class="bx" cx="240" cy="212" r="14"/>
<text x="240" y="217" text-anchor="middle">⊙</text>
<path class="ln" d="M240,226 V246" marker-end="url(#p434g)"/>
<rect class="bx" x="150" y="248" width="180" height="30" rx="5"/>
<text class="mono" x="240" y="268" text-anchor="middle">1×1 conv</text>
<path class="ln" d="M150,263 H80 V286" marker-end="url(#p434g)"/>
<path class="ln" d="M330,263 H400 V286" marker-end="url(#p434g)"/>
<rect class="bxo" x="20" y="288" width="150" height="30" rx="5"/>
<text class="s" x="95" y="307" text-anchor="middle">residual: add to x</text>
<rect class="bxo" x="310" y="288" width="150" height="30" rx="5"/>
<text class="s" x="385" y="307" text-anchor="middle">skip: to output head</text>
</svg>
<figcaption>Two filters, one squashed by tanh and one by a sigmoid, are multiplied element-wise: the sigmoid acts as a learned gate on the tanh features. Dilations cycle 1 … 512.</figcaption>
</figure>

Its legacy in time series is the dilated causal stack itself: TCN, ByteNet and most convolutional forecasters borrow the block. The softmax-over-values trick also rhymes with Chronos binning values into tokens (section 6).

## 4. Transformer forecasters

Attention is $\mathrm{softmax}(QK^\top/\sqrt{d})V$ with cost $O(L^2 d)$ in sequence length. On time series the sequence is long (thousands of points) and the signal is low-dimensional, so naive attention is both expensive and easy to overfit. The field split into two responses.

**Make attention cheaper or smarter:**

- **Informer** (Zhou et al., AAAI 2021, [arXiv 2012.07436](https://arxiv.org/abs/2012.07436)): *ProbSparse* attention keeps only queries whose attention distribution is "dominant" (a KL-based sampling), for $O(L \log L)$; self-attention distilling halves the sequence each layer; a generative-style decoder emits all $H$ steps in one forward pass. It introduced the ETT benchmark.
- **Autoformer** (Wu et al., NeurIPS 2021, [arXiv 2106.13008](https://arxiv.org/abs/2106.13008)): series decomposition inside the block (a moving-average trend), plus auto-correlation attention that finds period delays with the FFT and aggregates similar sub-series, again $O(L \log L)$.
- **FEDformer** (Zhou et al., ICML 2022, [arXiv 2201.12740](https://arxiv.org/abs/2201.12740)): attention in the frequency domain over a random subset of Fourier (or wavelet) modes, linear in $L$, with frequency-enhanced blocks and decomposition.

**Change the token:**

- **PatchTST** (Nie et al., ICLR 2023, [arXiv 2211.14730](https://arxiv.org/abs/2211.14730)): cut the series into patches (16 steps, stride 8), embed each patch as a token, and treat channels independently. Attention cost drops by a factor $P^2$, and each token now carries a local shape instead of one scalar. Masked-patch pretraining is optional.
- **iTransformer** (Liu et al., ICLR 2024, [arXiv 2310.06625](https://arxiv.org/abs/2310.06625)): invert the axes — one token per variate (its whole lookback), attention across variates, FFN per variate. Multivariate correlation moves from "between times" to "between series".
- **TFT** (Lim et al., [arXiv 1912.09363](https://arxiv.org/abs/1912.09363)): static covariate encoders, known future inputs, variable-selection networks, interpretable attention and quantile outputs. The engineering blueprint for real forecasting with covariates.

**The counterpoint:**

- **DLinear** (Zeng et al., AAAI 2023, [arXiv 2205.13504](https://arxiv.org/abs/2205.13504)): decompose into trend and seasonal parts, apply one linear layer to each, and it beat Informer/Autoformer/FEDformer on eight long-horizon benchmarks. The paper's real point was not "linear forever" but "the transformer baselines were weak and the benchmarks too easy". PatchTST and iTransformer later showed that well-designed transformers win again. Lesson: in time series, baselines and tuning matter more than architecture labels.

| Model | Year | Core idea | Complexity |
|---|---|---|---|
| Informer | 2021 | sparse attention, distilling, one-shot decoder | $O(L\log L)$ |
| Autoformer | 2021 | decomposition + auto-correlation | $O(L\log L)$ |
| FEDformer | 2022 | frequency-domain attention | $O(L)$ |
| DLinear | 2023 | decomposition + linear | $O(L)$ |
| PatchTST | 2023 | patch tokens, channel independence | $O((L/P)^2)$ |
| iTransformer | 2024 | variate tokens, cross-variate attention | $O(V^2)$ |

## 5. Recent architectures

- **N-BEATS** (Oreshkin et al., ICLR 2020, [arXiv 1905.10437](https://arxiv.org/abs/1905.10437)): stacks of fully connected blocks, each producing a backcast and a forecast through basis expansion, with doubly residual connections. The bases can be interpretable (polynomial trend, Fourier seasonality) or generic. **N-HiTS** adds multi-rate sampling and hierarchical interpolation for long horizons.
- **TimesNet** (Wu et al., ICLR 2023, [arXiv 2210.02186](https://arxiv.org/abs/2210.02186)): the FFT picks the top-$k$ periods, the 1D series is folded into a 2D array (period × intra-period), 2D convolutions capture intra- and inter-period variation, and it is unfolded back. One backbone serves forecasting, imputation, classification and anomaly detection.
- **TSMixer** (Chen et al., [arXiv 2303.06053](https://arxiv.org/abs/2303.06053)): all-MLP, alternating time-mixing and feature-mixing. No attention at all.
- **TimeMixer** (Wang et al., ICLR 2024, [arXiv 2405.14616](https://arxiv.org/abs/2405.14616)): multi-scale downsampling with past-decomposable mixing and future multi-predictor mixing.
- **State space**: S4/LSSL (Gu et al., [arXiv 2110.13985](https://arxiv.org/abs/2110.13985)) bring continuous-time linear SSMs with HiPPO initialization, trainable as convolutions; **Mamba** (Gu & Dao, [arXiv 2312.00752](https://arxiv.org/abs/2312.00752)) makes the SSM parameters input-dependent (selective), giving linear-time sequence modeling with a hardware-aware scan and roughly 5× the throughput of a same-size Transformer. **xLSTM** (Beck et al., [arXiv 2405.04517](https://arxiv.org/abs/2405.04517)) revives the LSTM with exponential gating and matrix memory (mLSTM) so it trains in parallel.

Why they matter here: long context, linear scaling, and a constant-size state for streaming. The trade-off is that selection is less expressive than full attention, which is exactly the trade-off the benchmarks keep measuring.

## 6. Time-series foundation models

The idea: pretrain a single model on a huge, heterogeneous corpus of series, then forecast a new series zero-shot, the way a language model completes text. It works because time series share primitives (trend, seasonality, level shifts) even when domains differ. Four design axes:

1. **Tokenization**: patches of raw values (TimesFM input patch 32, Moirai, TiRex), or values quantized into bins (Chronos).
2. **Backbone**: decoder-only transformer (TimesFM), T5 encoder-decoder (Chronos), encoder with group attention (Chronos-2), xLSTM (TiRex).
3. **Output**: point, quantiles (TimesFM 2.5: mean + 10 quantiles), mixture distributions (Moirai), samples (Chronos).
4. **Covariates and multivariate**: from univariate-only, to group attention over variates and covariates (Chronos-2), to any-variate attention (Moirai).

Concrete models:

- **TimesFM** (Das et al., Google, [arXiv 2310.10688](https://arxiv.org/abs/2310.10688)): decoder-only, 200M parameters, pretrained on 100B time points. Version 2.0 is 500M with context 2048; 2.5 is 200M with a quantile head ([HF cards](https://huggingface.co/google/timesfm-2.5-200m-pytorch)).
- **Chronos** (Ansari et al., Amazon, [arXiv 2403.07815](https://arxiv.org/abs/2403.07815)): scale the values, quantize them into tokens, and train T5 models from 20M to 710M parameters. Forecasting becomes language modeling over a small vocabulary.
- **Chronos-2** ([arXiv 2510.15821](https://arxiv.org/abs/2510.15821)): "from univariate to universal" — a 120M encoder with group attention, context 8192, horizon 1024, so covariates and multivariate targets are handled ([HF card](https://huggingface.co/amazon/chronos-2)).
- **Moirai** (Woo et al., Salesforce, [arXiv 2402.02592](https://arxiv.org/abs/2402.02592)): universal transformer, any-variate attention, mixture-distribution head, pretrained on LOTSA (27B observations).
- **TiRex** (NX-AI, NeurIPS 2025, [arXiv 2505.23719](https://arxiv.org/abs/2505.23719)): a 35M xLSTM with a masked in-context (CPM) objective, zero-shot across long and short horizons ([HF card](https://huggingface.co/NX-AI/TiRex)).

Evaluation: **GIFT-Eval** (Aksu et al., [arXiv 2410.10393](https://arxiv.org/abs/2410.10393)) scores zero-shot forecasting across 23 datasets, 144k series and 177M points with MASE and CRPS. Caveats: benchmark contamination, uneven covariate support, and the fact that a fine-tuned small model often still wins on a specific domain. The honest use is cold start and many-series settings, with a local backtest before deployment.

## 7. Probabilistic forecasting

A point forecast is a summary; a probabilistic forecast is the predictive distribution $p(y_{T+1 \dots T+H} \mid y_{\le T})$. The mean minimizes MSE, the median minimizes MAE, and neither tells you the risk.

Three families of output:

- **Parametric likelihood**: Gaussian, Student-t, log-normal, negative binomial for counts, or a mixture. **DeepAR** (Salinas et al., [arXiv 1704.04110](https://arxiv.org/abs/1704.04110)) is the template: an autoregressive RNN trained on many related series with a likelihood head and covariates, sampled to produce paths.
- **Quantile head**: output $\hat q_\tau$ for $\tau \in \{0.1, \dots, 0.9\}$, trained with pinball loss. The loss is asymmetric, so $q_{90}$ is penalized nine times more for being too low than for being too high. Crossing quantiles must be sorted or constrained.
- **Generative**: samples from a normalizing flow, diffusion model or mixture; needed when you care about the joint path, not just marginals.

Scoring:

- **Pinball / quantile loss** per level, averaged into a mean quantile loss (MQL).
- **CRPS**: $\int (F(x) - \mathbf{1}\{y \le x\})^2\,dx$. Proper, in target units, and it reduces to absolute error for a deterministic forecast.
- **Winkler score** for intervals, the metric behind many competition rankings.
- **Calibration**: PIT histogram and empirical coverage. A sharp but miscalibrated forecast is worse than a wide honest one.

For decisions (staffing, reserve, inventory) the number that matters is often a high quantile, and the cost is asymmetric. That is why the next section is energy.

## 8. Energy forecaster

Energy is the canonical time-series problem: strong daily, weekly and yearly seasonality; weather covariates; a hierarchy from substation to customer; and asymmetric costs (under-forecast demand means reserve or blackout, over-forecast means wasted capacity).

Public data:

- **ETT** ([ETDataset](https://github.com/zhouhaoyi/ETDataset)): two electricity transformers at two stations, load and oil temperature, 2016–2018. ETT-small has 70,080 rows; ETTh1/ETTh2 are hourly and ETTm1/ETTm2 15-minute; six load features plus oil temperature (OT), the usual target.
- **UCI ElectricityLoadDiagrams20112014** ([UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)): 370 clients, 15-minute kW, 2011–2014, Portuguese time. No missing values; clients that appear later are zeros, and DST days have 23 or 25 hours with zeros inserted.

```mermaid
flowchart TB
  A["meters / transformers<br/>15-min load"] --> B["clean + resample<br/>DST · zeros · gaps"]
  B --> C["features<br/>calendar · lags · weather"]
  C --> D["windows<br/>L past → H future"]
  D --> E["global model<br/>GBM · TCN · PatchTST · TSFM"]
  E --> F["quantiles<br/>q10 q50 q90"]
  F --> G["rolling-origin backtest<br/>MASE · pinball"]
  G --> H["dispatch / reserve<br/>dashboards"]
```

Practical recipe:

1. **Clean**: resample to a fixed grid, handle DST, fix zeros for new meters, interpolate short gaps and flag long ones.
2. **Features**: sin/cos of hour, weekday and month; holidays; lags 1, 24, 168; rolling mean/std; temperature (or heating/cooling degree days) when available; known-future calendar.
3. **Split by time** and scale on train only.
4. **Baseline first**: seasonal naive (same hour last week).
5. **Model**: one global model across many meters (LightGBM, TCN, PatchTST/iTransformer, or a foundation model zero-shot), with quantile outputs.
6. **Backtest**: rolling origin, horizon 24 h, refit weekly, score MASE and pinball per horizon, and look separately at peak hours.
7. **Operate**: monitor drift and q90 coverage, watch missing meters, recalibrate seasonally.

A small sketch: load at hour $h$ depends on the same hour yesterday, the same hour last week, the temperature, and whether it is a holiday. A 24-hour-ahead forecast with q10/q50/q90 is already enough to make a reserve decision. The model is rarely the bottleneck; the data pipeline and the backtest are.

## 9. Challenges

- **Nonstationarity and drift**: regimes, COVID, price shocks, new meters.
- **Horizon**: short-horizon forecasting is nearly solved; long-horizon error growth is not.
- **Structure**: multivariate dependence, missing data, irregular sampling.
- **Covariates**: known-future vs observed-past, and how to inject them without leakage.
- **Benchmarks**: leakage, weak baselines, and contamination for foundation models.
- **Probabilistic calibration** and decision-aware metrics, not just MAE.
- **Cost**: attention is $O(L^2)$; convolutions and SSMs are linear but less expressive per layer.
- **Reproducibility**: splits, scaling and metric choices can change the ranking more than the architecture does.

## References

1. Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. — accuracy: https://otexts.com/fpp3/accuracy.html, cross-validation: https://otexts.com/fpp3/tscv.html
2. van den Oord et al., *WaveNet: A Generative Model for Raw Audio*, 2016 — https://arxiv.org/abs/1609.03499
3. Bai, Kolter & Koltun, *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*, 2018 — https://arxiv.org/abs/1803.01271
4. Zhou et al., *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*, AAAI 2021 — https://arxiv.org/abs/2012.07436
5. Wu et al., *Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting*, NeurIPS 2021 — https://arxiv.org/abs/2106.13008
6. Zhou et al., *FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting*, ICML 2022 — https://arxiv.org/abs/2201.12740
7. Zeng et al., *Are Transformers Effective for Time Series Forecasting?*, AAAI 2023 — https://arxiv.org/abs/2205.13504
8. Nie et al., *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (PatchTST), ICLR 2023 — https://arxiv.org/abs/2211.14730
9. Liu et al., *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*, ICLR 2024 — https://arxiv.org/abs/2310.06625
10. Lim et al., *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting*, 2020 — https://arxiv.org/abs/1912.09363
11. Oreshkin et al., *N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting*, ICLR 2020 — https://arxiv.org/abs/1905.10437
12. Wu et al., *TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis*, ICLR 2023 — https://arxiv.org/abs/2210.02186
13. Chen et al., *TSMixer: An All-MLP Architecture for Time Series Forecasting*, 2023 — https://arxiv.org/abs/2303.06053
14. Wang et al., *TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting*, ICLR 2024 — https://arxiv.org/abs/2405.14616
15. Gu et al., *Combining Recurrent, Convolutional, and Continuous-time Models with Linear State-Space Layers*, 2021 — https://arxiv.org/abs/2110.13985
16. Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023 — https://arxiv.org/abs/2312.00752
17. Beck et al., *xLSTM: Extended Long Short-Term Memory*, 2024 — https://arxiv.org/abs/2405.04517
18. Das et al., *A Decoder-only Foundation Model for Time-Series Forecasting* (TimesFM), 2023 — https://arxiv.org/abs/2310.10688; cards: https://huggingface.co/google/timesfm-2.0-500m-pytorch, https://huggingface.co/google/timesfm-2.5-200m-pytorch
19. Ansari et al., *Chronos: Learning the Language of Time Series*, 2024 — https://arxiv.org/abs/2403.07815
20. Ansari et al., *Chronos-2: From Univariate to Universal Forecasting*, 2025 — https://arxiv.org/abs/2510.15821; card: https://huggingface.co/amazon/chronos-2
21. Woo et al., *Unified Training of Universal Time Series Forecasting Transformers* (Moirai), 2024 — https://arxiv.org/abs/2402.02592
22. Auer et al., *TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning*, NeurIPS 2025 — https://arxiv.org/abs/2505.23719; card: https://huggingface.co/NX-AI/TiRex
23. Aksu et al., *GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation*, 2024 — https://arxiv.org/abs/2410.10393
24. Salinas et al., *DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks*, 2017 — https://arxiv.org/abs/1704.04110
25. ETT dataset — https://github.com/zhouhaoyi/ETDataset
26. UCI ElectricityLoadDiagrams20112014 — https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
27. Google Research blog, *A decoder-only foundation model for time-series forecasting* — https://research.google/blog/a-decoder-only-foundation-model-for-time-series-forecasting/
