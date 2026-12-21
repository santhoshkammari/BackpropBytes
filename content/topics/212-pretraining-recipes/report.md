# 212 — Pretraining recipes

**Part:** 05 Deep Learning
**Section:** Training at Scale — Memory, Precision, Parallelism, Scaling Laws
**Status:** done
**Started:** 2026-12-21
**Method:** read the primary reports and dataset papers, cross-check with model cards

## What a pretraining recipe is

A recipe is every decision between "we have a corpus" and "we have a base model": which data, how it is cleaned, what tokenizer, how long and with what schedule, on what cluster, what you watch, and what you do when it breaks. The architecture is one line of config; the recipe is the rest.

Three facts set the scale of the problem:

- **Compute is linear in parameters and tokens.** A dense transformer costs about `C ≈ 6ND` FLOPs, six per parameter per token (Kaplan et al. 2020: https://arxiv.org/abs/2001.08361). A 70B model on 1.4T tokens is therefore ~5.9 × 10^23 FLOPs.
- **Data, not parameters, was the binding constraint for years.** GPT-3 trained 175B parameters on 300B tokens, 1.7 tokens per parameter (https://arxiv.org/abs/2005.14165). Chinchilla showed the same compute buys more with 70B parameters and 1.4T tokens, 20 per parameter (https://arxiv.org/abs/2203.15556). Later models then deliberately went the other way and overtrained small models because inference is paid forever.
- **At scale the hardware fails constantly.** Llama 3 405B saw 466 job interruptions in a 54-day window, 419 of them unexpected, and still kept above 90% effective training time (https://arxiv.org/abs/2407.21783). A recipe without a recovery plan is incomplete.

The rest follows the eight stages: data collection, quality heuristics, tokenizer training, training schedule, infrastructure, monitoring, common failures, and open-source recipes.

## 1. Data collection

### Where the tokens come from

Every open pretraining corpus is a mix of a few source families: web crawl, code, books, academic papers, Wikipedia, Q&A and forums, and more recently synthetic and domain data.

- **The Pile** is 825.18 GiB of English text from 22 diverse datasets (https://arxiv.org/abs/2101.00027). It was the first serious attempt to make a *research* corpus that looks like what a model actually needs, not just web text.
- **MassiveText** (Gopher) is 2.35 billion documents, about 10.5 TB; Gopher trained on 300B tokens, only 12.8% of it (https://arxiv.org/abs/2112.11446).
- **C4** was built from one April 2019 Common Crawl snapshot; after cleaning it is about 750 GB (https://arxiv.org/abs/1910.10683). For context, the T5 paper notes Common Crawl produces about 20 TB of scraped text every month.
- **GPT-3** used 41 monthly Common Crawl shards from 2016–2019: 45 TB of compressed plain text, 570 GB after filtering, roughly 400B BPE tokens. It trained on 300B tokens with a reweighted mix: Common Crawl 60%, WebText2 22%, Books1 8%, Books2 8%, Wikipedia 3% (https://arxiv.org/abs/2005.14165).
- **Open corpora now come in the trillions:** Dolma 3T tokens (https://arxiv.org/abs/2402.00159), FineWeb 15T (https://arxiv.org/abs/2406.17557), LLaMA 3 15.6T, Qwen2 7T, Qwen2.5 18T (https://arxiv.org/abs/2412.15115), DeepSeek-V2 8.1T (https://arxiv.org/abs/2405.04434), SmolLM2 11T (https://arxiv.org/abs/2502.02737).

### Crawling and extraction

Raw HTML is not training text. The pipeline is: fetch pages, extract the main content (boilerplate, nav, cookie banners out), detect language, and drop what you must not train on (PII, adult content, malware, paywalled or private material).

- LLaMA 3 built a custom HTML parser tuned for precision in boilerplate removal and content recall, kept math and code structure, kept `alt` text because math is often pre-rendered as images, and found markdown markers *hurt* a model trained mostly on web text, so removed them (https://arxiv.org/abs/2407.21783).
- Language ID is usually fastText: LLaMA 3 categorizes into 176 languages; C4 used `langdetect` and kept only English with probability ≥ 0.99.
- PII and safety filtering happen before training, not after: domain blocklists, PII detectors (e.g. Presidio in LLaMA 3's audio pipeline), and removal of known adult domains.

### Deduplication

Duplicates are not just wasted compute. They make memorization worse and they distort the loss (an eval set that leaked into training looks great and means nothing).

- **Exact substring** dedup uses suffix arrays; **fuzzy** dedup uses MinHash + LSH. Lee et al. 2021 show thorough dedup makes models emit memorized text **ten times less** often (https://arxiv.org/abs/2107.06499).
- **LLaMA 3** does three rounds: URL-level (keep the newest page per URL), document-level global MinHash, and line-level dedup (drop a line that appears more than 6 times in each bucket of 30M documents) (https://arxiv.org/abs/2407.21783).
- **FineWeb** is the best public ablation on *how* to dedup: MinHash over 5-grams with 112 hash functions, split into 14 buckets of 8. Counter-intuitively, deduplicating each crawl snapshot independently beat global dedup across all 96 snapshots: global dedup removes so much from early snapshots that late, lower-quality crawls get upsampled (https://arxiv.org/abs/2406.17557). More aggressive variants (URL dedup, line dedup) were worse still: URL dedup leaves 5.6T of 20T tokens, line dedup 4.4T, line dedup with a minimum of 3 sentences 2.9T.
- **Dolma** dedups at URL, document and paragraph level with Bloom filters (https://arxiv.org/abs/2402.00159).

### Mixing

The mix is a hyperparameter, tuned with small models, not a natural constant.

- **GPT-3** sampled higher-quality sources more often than their size: WebText2 was seen 2.9 times in 300B tokens while Common Crawl was seen 0.44 times (https://arxiv.org/abs/2005.14165).
- **LLaMA 3** used a knowledge classifier to downsample over-represented categories, ran scaling-law experiments on candidate mixes, and settled on roughly 50% general knowledge, 25% math and reasoning, 17% code and 8% multilingual tokens (https://arxiv.org/abs/2407.21783).
- **Annealing mix:** the last phase of training often switches to a smaller, higher-quality mix (see §4).

### Contamination

Benchmark leakage is a data problem with a data fix: n-gram overlap between the corpus and every eval set, then remove or flag. GPT-3 found overlaps but a bug in its filtering meant some remained, and retraining was too expensive (https://arxiv.org/abs/2005.14165). Gopher filtered documents similar to its test sets before training (https://arxiv.org/abs/2112.11446). LLaMA 3 runs contamination analyses and reports them next to scores (https://arxiv.org/abs/2407.21783). Decontaminate the *training* data and the *post-training* data separately.

<figure class="dg">
<svg viewBox="0 0 480 430" role="img" aria-label="The pretraining pipeline: collect sources, clean text, filter and dedup, train tokenizer, pretrain, watch and recover. An arrow from watch back to pretrain is labelled roll back, skip data, resume.">
<defs><marker id="r212a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="320" height="44" rx="6"/>
<text class="h" x="180" y="33" text-anchor="middle">Collect sources</text>
<text class="s m" x="180" y="49" text-anchor="middle">web · code · books · papers · wiki</text>
<path class="ln" d="M180,58 V84" marker-end="url(#r212a)"/>
<rect class="bx" x="20" y="84" width="320" height="44" rx="6"/>
<text class="h" x="180" y="103" text-anchor="middle">Clean text</text>
<text class="s m" x="180" y="119" text-anchor="middle">extract · LID · PII · toxicity</text>
<path class="ln" d="M180,128 V154" marker-end="url(#r212a)"/>
<rect class="bx" x="20" y="154" width="320" height="44" rx="6"/>
<text class="h" x="180" y="173" text-anchor="middle">Filter and dedup</text>
<text class="s m" x="180" y="189" text-anchor="middle">dedup · rules · classifier · decontam</text>
<path class="ln" d="M180,198 V224" marker-end="url(#r212a)"/>
<rect class="bx" x="20" y="224" width="320" height="44" rx="6"/>
<text class="h" x="180" y="243" text-anchor="middle">Train tokenizer</text>
<text class="s m" x="180" y="259" text-anchor="middle">train · freeze vocab · shard ids</text>
<path class="ln" d="M180,268 V294" marker-end="url(#r212a)"/>
<rect class="bxa" x="20" y="294" width="320" height="44" rx="6"/>
<text class="h" x="180" y="313" text-anchor="middle">Pretrain</text>
<text class="s m" x="180" y="329" text-anchor="middle">batch ramp · LR · parallelism · ckpt</text>
<path class="ln" d="M180,338 V364" marker-end="url(#r212a)"/>
<rect class="bxo" x="20" y="364" width="320" height="44" rx="6"/>
<text class="h" x="180" y="383" text-anchor="middle">Watch and recover</text>
<text class="s m" x="180" y="399" text-anchor="middle">loss · grad norm · MFU · evals</text>
<path class="la" d="M340,386 H372 V316 H340" marker-end="url(#r212a)"/>
<text class="h ac" x="378" y="300">spike?</text>
<text class="s" x="378" y="318">roll back</text>
<text class="s" x="378" y="334">skip data</text>
<text class="s" x="378" y="350">resume</text>
</svg>
<figcaption>The recipe as a loop: data work feeds training, and monitoring feeds back into it, not just into a dashboard.</figcaption>
</figure>

## 2. Quality heuristics

Filtering is the highest-leverage and least scientific part of the recipe. Two families exist: rules you can read, and classifiers that score documents.

### Rule-based filters

**C4** (https://arxiv.org/abs/1910.10683) is the canonical minimal set:

- keep only lines ending in terminal punctuation;
- drop pages with fewer than 3 sentences, keep lines with at least 5 words;
- drop pages containing a word from the "List of Dirty, Naughty, Obscene or Otherwise Bad Words";
- drop lines with "Javascript", pages with "lorem ipsum", pages with a curly bracket `{`;
- strip Wikipedia citation markers and boilerplate lines ("terms of use", "privacy policy", "cookies");
- deduplicate any repeated three-sentence span;
- keep only English (`langdetect`, p ≥ 0.99).

**Gopher/MassiveText** (https://arxiv.org/abs/2112.11446) adds statistics that catch machine-generated and low-content pages:

- 50 to 100,000 words; mean word length 3 to 10;
- symbol-to-word ratio ≤ 0.1 for `#` and for `…`;
- ≤ 90% of lines starting with a bullet, ≤ 30% of lines ending in an ellipsis;
- at least 80% of words contain an alphabetic character;
- at least two of the stop words {the, be, to, of, and, that, have, with};
- repetition removal, measured as duplicate line/paragraph fractions and repeated n-grams, with thresholds from 0.30 (line fraction) down to 0.10 (10-gram character fraction) (Table A1 of the paper).

Gopher deliberately avoided classifier-based filtering: a quality classifier trained on Wikipedia-like text "could inadvertently bias towards a certain demographic or erase certain dialects" (https://arxiv.org/abs/2112.11446). That concern has not gone away; it is why filter ablations are run on downstream evals and not only on loss.

**LLaMA 3** combines rules and models (https://arxiv.org/abs/2407.21783): duplicated n-gram coverage to kill repeated boilerplate, dirty-word counting, and a KL-divergence filter that removes documents with too many tokens that are outliers versus the corpus distribution.

### Model-based filters

- **FastText** classifiers that score how much a document looks like text Wikipedia would reference. LLaMA 1 used one, and it is still the cheap first pass in many corpora.
- **Llama-2-annotated DistilRoBERTa** quality classifiers: LLaMA 3 described quality requirements to Llama 2 chat, had it label cleaned documents, distilled the labels into a small classifier, and used the score to sub-select tokens.
- **FineWeb-Edu** distilled an educational-quality score and kept 1.3T of FineWeb's 15T tokens as FineWeb-Edu (https://arxiv.org/abs/2406.17557).
- **DCLM** found model-based filtering to be the single biggest lever: its fastText-based classifier plus a 2.6T-token training run beat other open-data models on MMLU 5-shot (https://arxiv.org/abs/2406.11794).

The lesson from the ablations is that the *evaluation* decides which filter is "quality". A filter that raises held-out perplexity can still lower downstream accuracy, and a filter that looks great on English benchmarks can delete dialects and non-English text. Measure per-domain, not just on average.

### Repetition and epochs

More data usually wins, but repeated data has diminishing returns. Muennighoff et al. trained up to 9T tokens with repetition and found up to **4 epochs** of repeated data is nearly as good as unique data, while at 40 epochs repetition is worthless (https://arxiv.org/abs/2305.16264). That is the empirical reason a small clean corpus can be run several epochs but a large one should stay near one pass. TinyLlama is the example: ~950B unique tokens from SlimPajama and StarCoder, run for about three epochs to reach 3T tokens (https://arxiv.org/abs/2401.02385).

## 3. Tokenizer training

### Why subwords

A character-level model has long sequences; a word-level model has an unbounded vocabulary and an unknown-token problem. Subword tokenization is the compromise: frequent strings become one token, rare words split into pieces.

- **BPE** (Sennrich et al. 2015) starts from characters and repeatedly merges the most frequent adjacent pair. It gives open-vocabulary translation by encoding rare words as sequences of subword units (https://arxiv.org/abs/1508.07909).
- **SentencePiece** (Kudo & Richardson 2018) trains directly on raw sentences, whitespace included, with a normalizer and the BPE or unigram algorithm. It is language-independent because it never assumes space-separated words, which matters for Chinese, Japanese, Korean and Thai (https://arxiv.org/abs/1808.06226).
- **Byte-level BPE** (used by tiktoken) maps text to bytes first, so every input is encodable, no `[UNK]`, and the encoding is lossless and reversible (https://github.com/openai/tiktoken).

### Vocab size is a real decision

Bigger vocabularies compress text more (shorter sequences, cheaper attention) but cost parameters in the embedding and the output softmax, and can leave rare tokens undertrained.

- LLaMA 2: 32k (https://arxiv.org/abs/2307.09288); Mistral 7B: 32k (https://arxiv.org/abs/2310.06825).
- LLaMA 3: 128,000 = 100k tiktoken tokens + 28k extra for non-English. Compression on English rose from 3.17 to 3.94 characters per token versus LLaMA 2, so the same training compute reads more text (https://arxiv.org/abs/2407.21783).
- Qwen2: 151,646 (https://arxiv.org/abs/2407.10671); Qwen2.5: 151,643 regular + 22 control tokens (https://arxiv.org/abs/2412.15115).
- GPT-NeoX's 50,280-token vocabulary, used by Dolma, had 50,057 tokens present in the tokenized corpus: about 0.4% of the vocabulary never appears and never gets a gradient (https://arxiv.org/abs/2402.00159).

### Practical procedure

1. Sample a few GB of *your* final, filtered mix (not raw crawl), across languages and code.
2. Train the tokenizer (SentencePiece/BPE or tiktoken BPE) with a target vocab, byte fallback, and the special tokens you need: BOS/EOS, turn markers, tool tokens.
3. Check characters-per-token **per domain**, not just on English. A tokenizer that is fine on English can double the token count on Hindi or code.
4. Freeze it, hash it, and record the hash in every training config. A tokenizer change silently invalidates all data shards and all checkpoints.

## 4. Training schedule

The schedule is the set of numbers that decide how fast the model learns and when it stops: sequence length, batch size, learning rate, warmup, decay shape, weight decay, clipping, and total tokens.

### Batch size

Larger batches give better gradient estimates and better hardware utilization; smaller batches are more sample-efficient early. The standard is a **batch ramp**:

- GPT-3 175B: 0.5M tokens for the small models, 3.2M for 175B, ramped linearly from 32k tokens over the first 4–12B tokens (https://arxiv.org/abs/2005.14165).
- PaLM 540B: 1M tokens until step 50k, 2M until 115k, 4M to the end (https://arxiv.org/abs/2204.02311).
- LLaMA 3 405B: 4M tokens at 4,096 context, 8M after 252M tokens, 16M after 2.87T tokens (https://arxiv.org/abs/2407.21783).
- Chinchilla 70B: 1.5M to 3M (https://arxiv.org/abs/2203.15556).
- Pythia: 2M tokens for all sizes (1024 × 2048) (https://arxiv.org/abs/2304.01373).

Smith et al. 2018 give the theory: at fixed compute, increasing the batch size can replace decaying the learning rate, because the noise scale `g = ε(N/B − 1)` depends on the ratio of learning rate to batch size (https://arxiv.org/abs/1711.00489).

### Learning rate, warmup, decay

- **Warmup** avoids early divergence when the optimizer state is cold: 375M tokens for GPT-3, 2,000 steps for LLaMA 2, 8,000 steps for LLaMA 3 405B, 5,000 steps for OLMo 7B.
- **Cosine decay** (SGDR: https://arxiv.org/abs/1608.03983) is the default: GPT-3 decays to 10% of peak over 260B tokens, LLaMA 1 and 2 decay to 10%, LLaMA 3 405B decays from 8 × 10^-5 to 8 × 10^-7 over 1.2M steps.
- **Inverse-square-root** is the other classic: PaLM uses 10^-2 for 10k steps then `1/√k` (https://arxiv.org/abs/2204.02311).
- **Warmup-Stable-Decay (WSD)** keeps the LR constant for most of the run and decays only at the end. That makes the run splittable: you can branch a decay at any checkpoint. MiniCPM named it (https://arxiv.org/abs/2404.06395) and SmolLM2 used it (https://arxiv.org/abs/2502.02737).
- **Linear decay** is used too: OLMo 7B used a linear schedule (https://arxiv.org/abs/2402.00838).
- **Cosine then anneal:** OLMo 2 truncates the cosine and switches to a linear decay to zero over 50–100B tokens of a high-quality mix, and finds the last part of a cosine can be replaced with little loss (https://arxiv.org/abs/2501.00656).

| Schedule | Shape | Why pick it |
|---|---|---|
| Cosine | warmup, then slow-to-fast-to-slow decay to ~10% | default, well tested |
| Inverse sqrt | warmup, then `1/√t` | never "ends"; works with uncertain token budget |
| WSD | warmup, flat, short decay | branch and continue later, cheap restarts |
| Linear | warmup, straight line to 0 | simple, used by OLMo 1 |

### Optimizer details

AdamW is the default: decoupled weight decay, β1 = 0.9, β2 = 0.95 (GPT-3 and LLaMA 2), ε = 1e-8 or 1e-5, weight decay 0.1, global gradient norm clip 1.0 (Loshchilov & Hutter 2017: https://arxiv.org/abs/1711.05101). PaLM instead used Adafactor with β2 = 1 − k^-0.8 and dynamic weight decay `lr²`.

There is no universal peak LR. It falls with model size in most families (GPT-3 6 × 10^-4 at 175B; LLaMA 3 3 × 10^-4 at 8B, 8 × 10^-5 at 405B), but not always (LLaMA 2 used 3 × 10^-4 for 7B/13B and 1.5 × 10^-4 for 34B/70B). μP is the trick for not sweeping it at scale: parametrize in maximal-update form, tune on a tiny model, and transfer. Yang et al. tuned on 40M parameters and beat published 6.7B GPT-3 numbers at 7% of the pretraining cost (https://arxiv.org/abs/2203.03466).

### How many tokens

Chinchilla's compute-optimal result was ~20 tokens per parameter. The industry then moved to **overtraining** because inference cost dominates:

| Model | Params | Tokens | Tokens / param | Why |
|---|---|---|---|---|
| GPT-3 | 175B | 300B | 1.7 | pre-Chinchilla |
| Chinchilla | 70B | 1.4T | 20 | compute-optimal |
| LLaMA 2 70B | 70B | 2T | 28.6 | still improving at 2T |
| LLaMA 3 405B | 405B | 15.6T | ~39 | serve many requests |
| SmolLM2 1.7B | 1.7B | 11T | ~6,500 | on-device, inference-bound |

The scaling-law answer and the business answer differ: pick the point that minimizes total cost including inference, not just training FLOPs.

### Sequence length and long context

Most pretraining runs at 2k–8k tokens (GPT-3 and PaLM 2,048; LLaMA 2 4,096; LLaMA 3 8,192 after the ramp). Long context is usually a *late* stage: LLaMA 3 extended 8K → 128K in six stages over ~800B tokens, checking that short-context evals recovered and needle tests passed at each length (https://arxiv.org/abs/2407.21783). Training long from the start wastes compute because attention cost grows quadratically.

### Annealing and mid-training

The end of the run is often a different phase: decay the LR to zero on a small, high-quality mix. LLaMA 3 anneals over the final 40M tokens with a high-quality mix, then Polyak-averages checkpoints (https://arxiv.org/abs/2407.21783). OLMo 2 calls its version mid-training. It is the cheapest place to add curated data, and it shows: annealing on GSM8k/MATH training sets improved LLaMA 3 8B by 24.0% and 6.4% respectively, though the effect was negligible for 405B (https://arxiv.org/abs/2407.21783).

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Stacked bar of the Llama 3 final data mix: general knowledge 50%, math and reasoning 25%, code 17%, multilingual 8%. Legend below repeats each label.">
<text class="h" x="20" y="22">LLaMA 3 final mix, 15.6T tokens</text>
<rect class="bxa" x="20" y="40" width="220" height="44"/>
<rect class="bx" x="240" y="40" width="110" height="44"/>
<rect class="bxo" x="350" y="40" width="75" height="44"/>
<rect class="bxw" x="425" y="40" width="35" height="44"/>
<text class="s" x="130" y="67" text-anchor="middle">general 50%</text>
<text class="s" x="295" y="67" text-anchor="middle">math 25%</text>
<text class="s" x="387" y="67" text-anchor="middle">code 17%</text>
<rect class="bxa" x="20" y="108" width="16" height="12"/>
<text class="s" x="44" y="119">general knowledge 50%</text>
<rect class="bx" x="20" y="130" width="16" height="12"/>
<text class="s" x="44" y="141">math and reasoning 25%</text>
<rect class="bxo" x="20" y="152" width="16" height="12"/>
<text class="s" x="44" y="163">code 17%</text>
<rect class="bxw" x="20" y="174" width="16" height="12"/>
<text class="s" x="44" y="185">multilingual 8%</text>
</svg>
<figcaption>The mix is not proportional to what the web contains; over-represented categories are downsampled and math/code are upsampled.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four learning-rate schedules on one plot: cosine decays smoothly to ten percent, WSD stays flat then decays, inverse square root decays fast then flattens, linear goes straight down. All share a short warmup.">
<defs><marker id="r212c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M70,240 H430" marker-end="url(#r212c)"/>
<path class="ln" d="M70,240 V60" marker-end="url(#r212c)"/>
<text class="s m" x="70" y="46">learning rate</text>
<text class="s m" x="430" y="258" text-anchor="end">steps</text>
<text class="s m" x="88" y="270" text-anchor="middle">warmup</text>
<text class="s m" x="280" y="270" text-anchor="middle">decay</text>
<path class="la" d="M70,240 L106,60 L106,60 L120,61 L133,63 L146,66 L160,71 L174,77 L187,84 L200,92 L214,100 L228,110 L241,120 L254,130 L268,141 L282,152 L295,162 L308,172 L322,182 L336,190 L349,198 L362,205 L376,211 L390,216 L403,219 L416,221 L430,222"/>
<path class="lo" d="M70,240 L106,60 L106,60 L120,60 L133,60 L146,60 L160,60 L174,60 L187,60 L200,60 L214,60 L228,60 L241,60 L254,60 L268,60 L282,60 L295,60 L308,60 L322,60 L336,60 L349,65 L362,77 L376,96 L390,121 L403,154 L416,193 L430,240"/>
<path class="lw" d="M70,240 L106,60 L120,133 L133,162 L146,179 L160,190 L174,198 L187,204 L200,209 L214,213 L228,217 L241,220 L254,222 L268,225 L282,227 L295,228 L308,230 L322,232 L336,233 L349,234 L362,235 L376,236 L390,237 L403,238 L416,239 L430,240"/>
<path class="ln dash" d="M70,240 L106,60 L106,60 L120,68 L133,75 L146,82 L160,90 L174,98 L187,105 L200,112 L214,120 L228,128 L241,135 L254,142 L268,150 L282,158 L295,165 L308,172 L322,180 L336,188 L349,195 L362,202 L376,210 L390,218 L403,225 L416,232 L430,240"/>
<line class="la" x1="20" y1="285" x2="40" y2="285"/>
<text class="s" x="46" y="289">cosine</text>
<line class="lo" x1="130" y1="285" x2="150" y2="285"/>
<text class="s" x="156" y="289">WSD</text>
<line class="lw" x1="230" y1="285" x2="250" y2="285"/>
<text class="s" x="256" y="289">inverse sqrt</text>
<line class="ln dash" x1="360" y1="285" x2="380" y2="285"/>
<text class="s" x="386" y="289">linear</text>
</svg>
<figcaption>Same warmup, different decay: cosine is the default, WSD lets you branch a decay at any point, inverse sqrt never ends, linear is the simplest.</figcaption>
</figure>

## 5. Infrastructure

### The cluster

A large run is a datacenter, not a machine. LLaMA 3 405B is the best public description (https://arxiv.org/abs/2407.21783):

- up to **16K H100 GPUs** (of a 24K-GPU cluster), 80 GB HBM3, 700 W each;
- 8 GPUs per server on NVLink, 400 Gbps interconnects, a three-layer Clos network with full bisection inside a 3,072-GPU pod and 1:7 oversubscription at the aggregation layer;
- **240 PB of storage** (Tectonic), 2 TB/s sustainable and 7 TB/s peak, sized for bursty checkpoint writes;
- jobs scheduled with MAST. Checkpoint state is 1 MB to 4 GB per GPU.

PaLM is the TPU-side counterpart: 6,144 TPU v4 chips, 46.2% model FLOPs utilization and 57.8% hardware utilization at 238.3K tokens/s (https://arxiv.org/abs/2204.02311).

### Parallelism

The reason a 405B model fits at all is that no single GPU holds it. The lineage (details in topic 209):

- **Data parallel (DP/DDP):** replicate the model, split the batch, all-reduce gradients.
- **ZeRO/FSDP:** shard optimizer state, gradients and parameters across data-parallel ranks. ZeRO reports an 8× increase in model size and 10× in achievable performance (https://arxiv.org/abs/1910.02054); FSDP is PyTorch's version (https://arxiv.org/abs/2304.11277).
- **Tensor parallel (TP):** split each layer's matrices across GPUs. Megatron-LM trained 8.3B parameters on 512 GPUs with 8-way model parallelism (https://arxiv.org/abs/1909.08053).
- **Pipeline parallel (PP):** split layers into stages, pass activations between them.
- **3D/4D:** TP × PP × DP × context parallel. LLaMA 3 405B used TP=8 and PP=16 throughout, DP=64 or 128 in the 8K-context stage, and CP=16 during the 128K long-context stage.

### Throughput and MFU

Model FLOPs utilization = achieved model FLOPs / hardware peak FLOPs. It is the one number that compares runs fairly across model sizes:

| Model | Accelerator | MFU |
|---|---|---|
| GPT-3 175B | V100 | 21.3% |
| Gopher 280B | TPU v3 | 32.5% |
| Megatron-Turing NLG 530B | A100 | 30.2% |
| PaLM 540B | TPU v4 | 46.2% |
| LLaMA 3 405B | H100 | 38–43% |

(PaLM table 3: https://arxiv.org/abs/2204.02311; LLaMA 3: https://arxiv.org/abs/2407.21783.) The remaining time goes to data loading, communication, checkpointing, and failures.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A cluster sketch: two GPU nodes, each with eight H100 GPUs on NVLink, connected over InfiniBand or RoCE at 400 Gbps to a job scheduler, and to 240 PB of checkpoint storage.">
<defs><marker id="r212d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="230" height="120" rx="6"/>
<text class="s" x="135" y="40" text-anchor="middle">one node: 8 × H100, NVLink</text>
<rect class="bxa" x="32" y="52" width="46" height="30" rx="3"/><text class="s mono" x="55" y="72" text-anchor="middle">GPU</text>
<rect class="bxa" x="84" y="52" width="46" height="30" rx="3"/><text class="s mono" x="107" y="72" text-anchor="middle">GPU</text>
<rect class="bxa" x="136" y="52" width="46" height="30" rx="3"/><text class="s mono" x="159" y="72" text-anchor="middle">GPU</text>
<rect class="bxa" x="188" y="52" width="46" height="30" rx="3"/><text class="s mono" x="211" y="72" text-anchor="middle">GPU</text>
<rect class="bxa" x="32" y="90" width="46" height="30" rx="3"/><text class="s mono" x="55" y="110" text-anchor="middle">GPU</text>
<rect class="bxa" x="84" y="90" width="46" height="30" rx="3"/><text class="s mono" x="107" y="110" text-anchor="middle">GPU</text>
<rect class="bxa" x="136" y="90" width="46" height="30" rx="3"/><text class="s mono" x="159" y="110" text-anchor="middle">GPU</text>
<rect class="bxa" x="188" y="90" width="46" height="30" rx="3"/><text class="s mono" x="211" y="110" text-anchor="middle">GPU</text>
<rect class="bx" x="20" y="170" width="230" height="120" rx="6"/>
<text class="s" x="135" y="190" text-anchor="middle">another node, same shape</text>
<rect class="bx" x="32" y="202" width="46" height="30" rx="3"/><text class="s mono" x="55" y="222" text-anchor="middle">GPU</text>
<rect class="bx" x="84" y="202" width="46" height="30" rx="3"/><text class="s mono" x="107" y="222" text-anchor="middle">GPU</text>
<rect class="bx" x="136" y="202" width="46" height="30" rx="3"/><text class="s mono" x="159" y="222" text-anchor="middle">GPU</text>
<rect class="bx" x="188" y="202" width="46" height="30" rx="3"/><text class="s mono" x="211" y="222" text-anchor="middle">GPU</text>
<rect class="bx" x="32" y="240" width="46" height="30" rx="3"/><text class="s mono" x="55" y="260" text-anchor="middle">GPU</text>
<rect class="bx" x="84" y="240" width="46" height="30" rx="3"/><text class="s mono" x="107" y="260" text-anchor="middle">GPU</text>
<rect class="bx" x="136" y="240" width="46" height="30" rx="3"/><text class="s mono" x="159" y="260" text-anchor="middle">GPU</text>
<rect class="bx" x="188" y="240" width="46" height="30" rx="3"/><text class="s mono" x="211" y="260" text-anchor="middle">GPU</text>
<rect class="bxo" x="300" y="120" width="150" height="60" rx="6"/>
<text class="h" x="375" y="145" text-anchor="middle">IB / RoCE</text>
<text class="s m" x="375" y="163" text-anchor="middle">400 Gbps</text>
<path class="ln" d="M250,80 H280 V135 H300" marker-end="url(#r212d)"/>
<path class="ln" d="M250,230 H280 V165 H300" marker-end="url(#r212d)"/>
<rect class="bx" x="300" y="20" width="150" height="60" rx="6"/>
<text class="h" x="375" y="45" text-anchor="middle">checkpoints</text>
<text class="s m" x="375" y="63" text-anchor="middle">240 PB storage</text>
<path class="ln dash" d="M375,80 V120" marker-end="url(#r212d)"/>
<rect class="bx" x="300" y="220" width="150" height="60" rx="6"/>
<text class="h" x="375" y="245" text-anchor="middle">job scheduler</text>
<text class="s m" x="375" y="263" text-anchor="middle">Slurm / MAST</text>
<path class="ln dash" d="M300,250 H250" marker-end="url(#r212d)"/>
<text class="s m" x="20" y="322">one collective moves megabytes; one failure stops the job</text>
</svg>
<figcaption>The shape of a training cluster: fast links inside a node, a fabric between nodes, a scheduler above, and storage for checkpoints.</figcaption>
</figure>

### Checkpointing and scheduling

Checkpoints are both the recovery mechanism and the scientific record. Keep: model, optimizer, scheduler step, data-loader position (so a resume is deterministic), and RNG state. Write sharded and asynchronously if you can: a 405B model checkpoint is hundreds of GB and the storage fabric sees bursty writes. Decide the interval from (checkpoint cost) vs (expected work lost per failure). LLaMA 3 aimed to minimize GPU pause time and increase checkpoint frequency for exactly that trade (https://arxiv.org/abs/2407.21783).

## 6. Monitoring

What you watch, and what you do about it:

**Optimization signals**
- training loss (smoothed) and a held-out validation loss on a fixed set;
- gradient norm (pre-clip): a sudden jump is the earliest spike warning;
- update norm and parameter norm;
- z-loss / logit norm / attention entropy if you use them;
- per-domain loss on a small tagged validation set, to catch a data-mix bug.

**Hardware and system signals**
- tokens/s, step time, MFU, and their per-rank distribution (a straggler shows as a fat tail);
- GPU ECC/Xid errors, HBM temperature, throttle events, NIC errors, NVLink errors;
- checkpoint write/read time and failures;
- restart counts and time lost (LLaMA 3 logged 466 interruptions in 54 days).

**Evaluation**
- downstream evals at fixed token milestones, on decontaminated sets;
- generation samples (does it repeat? is it code? does it stop?);
- contamination checks on every eval you report.

**What to log for reproducibility:** config, code commit, tokenizer hash, data mix version and manifest hash, seed, and the exact checkpoint lineage of the run.

## 7. Common failures

| Symptom | Likely cause | What to do |
|---|---|---|
| Loss spikes, then recovers | rare interaction of a data batch with the current weights | roll back ~100 steps, skip 200–500 batches, resume (PaLM's fix); add z-loss or logit capping; lower the peak LR |
| Loss goes NaN/Inf | fp16 overflow, exploding logits, bad LR | switch to bf16, clip harder, lower LR, skip the batch, check the data for garbage |
| Loss flat from step 0 | LR too low, frozen params, label/prompt shift, empty batch | overfit one batch as a sanity test; print logits and labels |
| Loss drops, then climbs | overfitting or a bad data mix | more unique data, re-tune the mix, fewer epochs |
| Throughput collapses | straggler node, thermal throttle, network flap, data-loader starvation | inspect per-rank step times, drain the node, prefetch more |
| Same node crashes repeatedly | hardware (GPU, HBM, NIC, PSU) | cordon/drain it, let the scheduler move the job |
| Metrics too good | eval contamination | decontaminate, re-evaluate |
| Model repeats or degenerates | too many epochs on dirty data, repetition in the corpus | dedup, filter repeated n-grams, add fresh data |
| Resume gives different loss | non-deterministic data order or RNG | save data-loader state and RNG; PaLM was fully bitwise reproducible from any checkpoint |
| Checkpoint save stalls training | storage burst | async/sharded checkpoints, more frequent but smaller writes |

The two hard-won lessons: (1) a spike is usually *state × data*, not bad data alone; PaLM re-ran the same batches from an earlier checkpoint and saw no spike (https://arxiv.org/abs/2204.02311). (2) At scale, failures are routine, not exceptional: for LLaMA 3 405B, ~78% of unexpected interruptions were hardware, GPU issues were 58.7%, and 6 were silent data corruption (https://arxiv.org/abs/2407.21783). Design for restart, and detect silent corruption with an eval you trust.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A loss curve with a spike. A dashed arrow goes from the spike back to an earlier checkpoint, a shaded gap marks skipped batches, and the curve resumes lower and continues down.">
<defs><marker id="r212e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,250 H450" marker-end="url(#r212e)"/>
<path class="ln" d="M60,250 V60" marker-end="url(#r212e)"/>
<text class="s m" x="60" y="46">loss</text>
<text class="s m" x="450" y="268" text-anchor="end">steps</text>
<path class="la" d="M60,80 C100,120 150,150 200,160 L215,150 L225,100 L235,70 L245,150 L255,175"/>
<path class="la dash" d="M245,70 C220,90 210,130 202,156" marker-end="url(#r212e)"/>
<path class="lo" d="M280,170 C330,180 390,198 450,205"/>
<circle class="fa" cx="200" cy="160" r="4"/>
<text class="s" x="188" y="180" text-anchor="end">checkpoint</text>
<text class="s wa" x="252" y="60">spike</text>
<text class="s m" x="290" y="158">resume</text>
<line class="gr dash" x1="200" y1="80" x2="200" y2="250"/>
<line class="gr dash" x1="280" y1="80" x2="280" y2="250"/>
<text class="s m" x="240" y="270" text-anchor="middle">skip 200–500 data batches</text>
</svg>
<figcaption>On a spike: roll back to a checkpoint before it, skip the batches that triggered it, resume. The skipped region is why the curve does not retrace the same path.</figcaption>
</figure>

## 8. Open-source recipes

The useful thing about open models is that you can read the whole recipe. A comparison (numbers from the papers and model cards):

| Model | Params | Tokens | Batch | Peak LR | Schedule | Data |
|---|---|---|---|---|---|---|
| Pythia 12B | 12B | 300B | 2M | 1.2e-4 | cosine to 10% | The Pile (and a deduped copy) |
| BLOOM | 176B | 341B + 25B repeat | – | – | cosine over 410B bound, 375M warmup | ROOTS |
| LLaMA 2 70B | 70B | 2T | 4M | 1.5e-4 | cosine, 2k warmup, to 10% | public mix |
| LLaMA 3 405B | 405B | 15.6T | 4M → 16M | 8e-5 | cosine to 8e-7, 8k warmup | 50/25/17/8 mix |
| OLMo 7B | 7B | 2.46T | ~4M | 3e-4 | linear | Dolma |
| OLMo 2 7B | 7B | 4.05T | – | 3e-4 | cosine, then linear mid-training | OLMo mix |
| TinyLlama 1.1B | 1.1B | 3T | 2M | 4e-4 | cosine, 2k warmup | SlimPajama + StarCoder |
| SmolLM2 1.7B | 1.7B | 11T | ~2M | 5e-4 | WSD | FineWeb-Edu, DCLM, Stack |
| Qwen2.5 7B | 7.6B | 18T | – | – | – | multilingual, 29+ languages |
| DeepSeek-V2 | 236B total / 21B active | 8.1T | – | – | – | multi-source |

(`–` means not disclosed in the source I read; don't invent it.)

Sources: Pythia https://arxiv.org/abs/2304.01373, BLOOM https://arxiv.org/abs/2211.05100, LLaMA 2 https://arxiv.org/abs/2307.09288, LLaMA 3 https://arxiv.org/abs/2407.21783, OLMo https://arxiv.org/abs/2402.00838, OLMo 2 https://arxiv.org/abs/2501.00656, TinyLlama https://arxiv.org/abs/2401.02385, SmolLM2 https://arxiv.org/abs/2502.02737, Qwen2.5 https://arxiv.org/abs/2412.15115, DeepSeek-V2 https://arxiv.org/abs/2405.04434.

### Codebases to read or run

- **nanoGPT** (Karpathy, https://github.com/karpathy/nanoGPT): the smallest complete pretraining loop, good for learning the shape.
- **GPT-NeoX** (https://arxiv.org/abs/2204.06745): the EleutherAI stack, Pythia's codebase.
- **Megatron-LM** (https://arxiv.org/abs/1909.08053): tensor/pipeline parallelism and optimized kernels.
- **OLMo** (https://github.com/allenai/OLMo): end-to-end, including Dolma and the evaluation harness.
- **torchtitan / litgpt / nanotron**: modern minimal distributed training stacks.
- **MiniCPM** (https://github.com/OpenBMB/MiniCPM) and **SmolLM** (https://github.com/huggingface/smollm) for WSD and small-model recipes.

## A recipe you can actually run

1. **Get data.** 100B+ tokens of your mix. Extract text, filter language, remove PII and adult content.
2. **Clean.** Dedup (URL → document → line), apply C4/Gopher-style rules, then one model-based classifier. Decontaminate against every eval.
3. **Tokenize.** Train the tokenizer on the final mix, check chars/token per domain, freeze and hash it. Shard to fixed-length sequences.
4. **Small runs first.** 100M–1B params, 10–20B tokens, cosine to 10%, batch ramp. Sweep LR with μP transfer rather than at full size. Overfit one batch to prove the loop.
5. **Decide the budget.** Use a scaling law fit on your small runs to choose N and D. Chinchilla if training cost dominates; overtrain if inference does.
6. **Run.** Parallelize, checkpoint every 30–60 min, log loss/grad norm/MFU, watch per-rank step time, and automate rollback on spikes.
7. **Anneal.** At the end, decay the LR to zero on the highest-quality mix you have, and evaluate there.
8. **Verify before you believe.** Held-out loss, downstream evals with contamination numbers, and a sample of generations. "Done" means the numbers are on the eval, not that the job exited 0.

## Sources

- Chinchilla, *Training Compute-Optimal Large Language Models*: https://arxiv.org/abs/2203.15556
- Kaplan et al., *Scaling Laws for Neural Language Models*: https://arxiv.org/abs/2001.08361
- GPT-3, *Language Models are Few-Shot Learners*: https://arxiv.org/abs/2005.14165
- Gopher, *Scaling Language Models*: https://arxiv.org/abs/2112.11446
- T5/C4, *Exploring the Limits of Transfer Learning*: https://arxiv.org/abs/1910.10683
- The Pile: https://arxiv.org/abs/2101.00027
- FineWeb: https://arxiv.org/abs/2406.17557
- DCLM: https://arxiv.org/abs/2406.11794
- Dolma: https://arxiv.org/abs/2402.00159
- LLaMA: https://arxiv.org/abs/2302.13971 · LLaMA 2: https://arxiv.org/abs/2307.09288 · LLaMA 3: https://arxiv.org/abs/2407.21783
- PaLM: https://arxiv.org/abs/2204.02311
- Pythia: https://arxiv.org/abs/2304.01373
- BLOOM: https://arxiv.org/abs/2211.05100
- OLMo: https://arxiv.org/abs/2402.00838 · OLMo 2: https://arxiv.org/abs/2501.00656
- SmolLM2: https://arxiv.org/abs/2502.02737 · TinyLlama: https://arxiv.org/abs/2401.02385 · MiniCPM: https://arxiv.org/abs/2404.06395
- Qwen2: https://arxiv.org/abs/2407.10671 · Qwen2.5: https://arxiv.org/abs/2412.15115 · DeepSeek-V2: https://arxiv.org/abs/2405.04434
- Megatron-LM: https://arxiv.org/abs/1909.08053 · ZeRO: https://arxiv.org/abs/1910.02054 · FSDP: https://arxiv.org/abs/2304.11277
- μP / μTransfer: https://arxiv.org/abs/2203.03466
- BPE: https://arxiv.org/abs/1508.07909 · SentencePiece: https://arxiv.org/abs/1808.06226 · tiktoken: https://github.com/openai/tiktoken
- AdamW: https://arxiv.org/abs/1711.05101 · SGDR (cosine): https://arxiv.org/abs/1608.03983 · batch size ramp: https://arxiv.org/abs/1711.00489
- Deduplication: https://arxiv.org/abs/2107.06499 · Data repetition: https://arxiv.org/abs/2305.16264
- GPT-NeoX: https://arxiv.org/abs/2204.06745
