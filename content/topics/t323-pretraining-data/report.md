# 323 — Pretraining data

**Part:** 09 Large Language Models > Pretraining — Data, Objective & Scaling > Pretraining data
**Status:** done
**Started:** 2026-12-20
**Method:** Long read in this section → primary sources → source notes → report

The model can only learn what the data shows it. Architecture gets the attention, but the
pretraining corpus decides what the model knows, how cleanly it generalizes, and how much it
memorizes. This note follows one question all the way down: where does the text come from, how is
it cleaned, and how do deduplication and near-duplicate detection actually work?

## 1. Where the training data comes from

Pretraining text comes from two places.

**Web crawl is the bulk.** The Common Crawl Foundation has crawled the public web since 2008 and
releases a snapshot roughly every month. The corpus is measured in petabytes, it is free to use,
and it is the base of most open pretraining datasets (Common Crawl, https://commoncrawl.org/overview;
Gao et al., 2020, arXiv:2101.00027). FineWeb is built from 96 Common Crawl snapshots alone
(Penedo et al., 2024, arXiv:2406.17557). LLaMA 1 drew 67% of its tokens from Common Crawl and 15%
from C4, itself a filtered Common Crawl subset (Touvron et al., 2023, arXiv:2302.13971). OLMo 2's
3.90T-token mix is more than 95% web data (OLMo 2, arXiv:2501.00656).

**Curated sources add diversity.** Books, papers, code, Wikipedia, Q&A sites, legal opinions,
patents, medical abstracts, emails, subtitles, math problems. They are small in tokens but
different in kind, and diversity is the point of The Pile (Gao et al., 2020, arXiv:2101.00027).
Modern mixes keep the same shape: RedPajama-1T combined seven sources, and Dolma's 3T-token
corpus spans web, code, papers, books, encyclopedic text and social media (Together AI,
https://www.together.ai/blog/redpajama; Soldaini et al., 2024, arXiv:2402.00159).

How much text a model sees has grown by orders of magnitude:

| Model | Year | Pretraining tokens |
| --- | --- | --- |
| GPT-3 | 2020 | 300B (Brown et al., 2020, arXiv:2005.14165) |
| Gopher | 2021 | 300B, 12.8% of MassiveText (Rae et al., 2021, arXiv:2112.11446) |
| PaLM | 2022 | 780B, one epoch (Chowdhery et al., 2022, arXiv:2204.02311) |
| Chinchilla | 2022 | 1.4T for 70B parameters (Hoffmann et al., 2022, arXiv:2203.15556) |
| LLaMA 1 | 2023 | 1.0T (7B, 13B) to 1.4T (33B, 65B) (Touvron et al., 2023) |
| Llama 2 | 2023 | 2T (Touvron et al., 2023, arXiv:2307.09288) |
| Llama 3 | 2024 | 15T multilingual tokens (Dubey et al., 2024, arXiv:2407.21783) |

## 2. Common Crawl filtration: from crawl to corpus

Common Crawl is a crawl, not a dataset. One snapshot contains billions of pages and hundreds of
terabytes, and most of it is not prose: menus, cookie banners, footers, ads, SEO spam, broken
encodings (Common Crawl, https://commoncrawl.org/get-started).

It ships in three forms. **WARC** holds the raw HTTP response and page HTML. **WAT** holds computed
metadata and links as JSON. **WET** holds plain text already extracted from the HTML. WET is the
convenient choice and the wrong one for quality work: both The Pile and FineWeb found it keeps too
much boilerplate and menu text, and both extract from WARC instead with jusText or trafilatura
(Gao et al., 2020; Penedo et al., 2024).

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="One Common Crawl snapshot has three formats: WARC with raw HTTP and HTML, WAT with metadata and links, and WET with plain text that still contains boilerplate. Most pipelines start from WARC.">
<defs><marker id="r323a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One crawl snapshot, three file formats</text>
<rect class="bxa" x="20" y="66" width="128" height="64" rx="6"/>
<text x="84" y="92" text-anchor="middle">Common Crawl</text>
<text class="s m" x="84" y="110" text-anchor="middle">monthly snapshot</text>
<rect class="bx" x="200" y="34" width="262" height="42" rx="6"/>
<text class="s" x="214" y="52">WARC</text><text class="s m" x="214" y="68">raw HTTP response + page HTML</text>
<rect class="bx" x="200" y="88" width="262" height="42" rx="6"/>
<text class="s" x="214" y="106">WAT</text><text class="s m" x="214" y="122">metadata + links, as JSON</text>
<rect class="bxw" x="200" y="142" width="262" height="42" rx="6"/>
<text class="s" x="214" y="160">WET</text><text class="s m" x="214" y="176">plain text, boilerplate left in</text>
<path class="ln" d="M148,84 L196,56" marker-end="url(#r323a)"/>
<path class="ln" d="M148,98 H196" marker-end="url(#r323a)"/>
<path class="ln" d="M148,112 L196,160" marker-end="url(#r323a)"/>
<text class="s m" x="20" y="214">Most pipelines start from WARC, not WET.</text>
</svg>
<figcaption>WET is easiest to use, but it carries the menus and footers; WARC keeps the HTML so a better extractor can do the job.</figcaption>
</figure>

The standard filtration order, cheapest first:

1. **URL filtering.** Block adult, spam and malware domains with a blocklist; drop duplicate URLs.
   Common Crawl's crawler already obeys robots.txt (Common Crawl FAQ, https://commoncrawl.org/faq).
2. **Text extraction.** trafilatura or jusText over WARC HTML, to keep the article and drop the chrome.
3. **Language identification.** fastText, usually with a threshold: CCNet keeps a language when the
   score is above 0.5 (Wenzek et al., 2019, arXiv:1911.00359); FineWeb keeps English at 0.65 or above
   (Penedo et al., 2024).
4. **Quality filtering.** Rules, model scores and classifiers (section 4).
5. **Deduplication.** Exact first, then near-duplicate (sections 8 and 9).
6. **Safety.** Toxicity filters, PII removal, URL blocklists.

The original CCNet pipeline shows how much the first steps matter. Paragraph-level deduplication
alone removed **70% of the text** in a snapshot, because navigation menus, cookie warnings and
contact blocks repeat on every page. After dedup it ran fastText language ID (176 languages), then
scored each paragraph with a 5-gram Kneser-Ney KenLM trained on Wikipedia, split each language into
three equal perplexity buckets (head, middle, tail), and kept only the head (Wenzek et al., 2019,
arXiv:1911.00359).

C4, the cleaned Common Crawl behind T5, took the rule-based route: keep only lines ending in terminal
punctuation, keep lines with at least five words, drop pages with fewer than three sentences, drop
pages with a bad word from the standard blocklist, drop lines containing "javascript", drop pages with
"lorem ipsum" or a curly brace, drop boilerplate policy lines, strip Wikipedia citation markers, keep
only English with langdetect at 0.99, and deduplicate any repeated three-sentence span. The result was
about 750 GB of text (Raffel et al., 2020, arXiv:1910.10683).

Gopher's MassiveText mixed rules with models: document length, average word length, symbol-to-word
ratio, a stop-word check (at least two of "the, be, to, of, and, that, have, with"), repetition
thresholds on lines, paragraphs and n-grams, MinHash dedup, and a final filter that removes training
documents resembling the test sets (Rae et al., 2021, arXiv:2112.11446).

## 3. The Pile: curation first

The Pile (EleutherAI, 2020) took the other philosophy: instead of pushing one web crawl through
better filters, assemble many high-quality sources and let the mix teach breadth. It is
**825.18 GiB** of English text in **22 subsets**, with weights so small high-quality sets are seen
more than once (Wikipedia runs for 3 epochs, PubMed Central and arXiv for 2), giving 1,254.20 GiB
of effective training data (Gao et al., 2020, arXiv:2101.00027).

| Subset | Raw size | Weight | Subset | Raw size | Weight |
| --- | --- | --- | --- | --- | --- |
| Pile-CC | 227.12 GiB | 18.11% | USPTO Backgrounds | 22.90 GiB | 3.65% |
| Books3 | 100.96 GiB | 12.07% | PubMed Abstracts | 19.26 GiB | 3.07% |
| GitHub | 95.16 GiB | 7.59% | Gutenberg (PG-19) | 10.88 GiB | 2.17% |
| PubMed Central | 90.27 GiB | 14.40% | OpenSubtitles | 12.98 GiB | 1.55% |
| OpenWebText2 | 62.77 GiB | 10.01% | Wikipedia (en) | 6.38 GiB | 1.53% |
| arXiv | 56.21 GiB | 8.96% | DM Mathematics | 7.75 GiB | 1.24% |
| FreeLaw | 51.15 GiB | 6.12% | Ubuntu IRC | 5.52 GiB | 0.88% |
| Stack Exchange | 32.20 GiB | 5.13% | BookCorpus2 | 6.30 GiB | 0.75% |

The Pile's own web slice, Pile-CC, is only 18% of the mix by weight. It was extracted from WARC with
jusText, then filtered with a fastText classifier trained to separate OpenWebText2 from Common
Crawl; the classifier's scores were thresholded with a Pareto distribution at α = 3, which kept
**23.9%** of the documents (Gao et al., 2020).

The Pile also shows how dedup was done before pipelines existed. Because of memory limits it did
**not** deduplicate Pile-wide. It ran MinHashLSH (10 hash functions, approximate Jaccard 0.5)
inside OpenWebText2 and Pile-CC only, where duplicates were most likely. That found **28%**
duplicates in OpenWebText2 and **26%** in the Common Crawl slice. The authors describe the
engineering: Cassandra ran out of memory and corrupted its database three quarters of the way
through, Mongo was too slow, and the job finally ran on one machine with enough RAM for in-memory
LSH (Gao et al., 2020).

## 4. Cleaning the mess: the filter families

Two different jobs hide under "cleaning".

**Deduplication** removes repeated text: the same page under many URLs, syndicated articles,
boilerplate, license blocks, mirrored sites. It helps generalization and reduces verbatim
memorization (Lee et al., 2022, arXiv:2107.06499).

**Quality filtering** removes unique but useless text: spam, keyword lists, broken markup, machine
translation garbage, adult content, empty pages.

They are complementary, and both are usually applied in several rounds. The filter toolbox has
three levels:

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="Three filter families: rules such as terminal punctuation and bad word lists, statistical scores such as KenLM perplexity against Wikipedia, and learned classifiers such as fastText quality models or educational classifiers.">
<text class="h" x="20" y="24">Three filter families, cheapest first</text>
<rect class="bxa" x="20" y="42" width="138" height="34" rx="5"/>
<text x="89" y="64" text-anchor="middle">Rules</text>
<rect class="bx" x="20" y="88" width="138" height="30" rx="4"/><text class="s" x="89" y="107" text-anchor="middle">terminal punct.</text>
<rect class="bx" x="20" y="124" width="138" height="30" rx="4"/><text class="s" x="89" y="143" text-anchor="middle">min words / length</text>
<rect class="bx" x="20" y="160" width="138" height="30" rx="4"/><text class="s" x="89" y="179" text-anchor="middle">bad-word list</text>
<rect class="bx" x="20" y="196" width="138" height="30" rx="4"/><text class="s" x="89" y="215" text-anchor="middle">repeated lines</text>
<rect class="bxa" x="171" y="42" width="138" height="34" rx="5"/>
<text x="240" y="64" text-anchor="middle">Model score</text>
<rect class="bx" x="171" y="88" width="138" height="30" rx="4"/><text class="s" x="240" y="107" text-anchor="middle">KenLM perplexity</text>
<rect class="bx" x="171" y="124" width="138" height="30" rx="4"/><text class="s" x="240" y="143" text-anchor="middle">Wikipedia-like</text>
<rect class="bx" x="171" y="160" width="138" height="30" rx="4"/><text class="s" x="240" y="179" text-anchor="middle">language ID</text>
<rect class="bx" x="171" y="196" width="138" height="30" rx="4"/><text class="s" x="240" y="215" text-anchor="middle">MinHash Jaccard</text>
<rect class="bxa" x="322" y="42" width="138" height="34" rx="5"/>
<text x="391" y="64" text-anchor="middle">Classifier</text>
<rect class="bx" x="322" y="88" width="138" height="30" rx="4"/><text class="s" x="391" y="107" text-anchor="middle">fastText quality</text>
<rect class="bx" x="322" y="124" width="138" height="30" rx="4"/><text class="s" x="391" y="143" text-anchor="middle">LLM-labelled score</text>
<rect class="bx" x="322" y="160" width="138" height="30" rx="4"/><text class="s" x="391" y="179" text-anchor="middle">educational score</text>
<rect class="bx" x="322" y="196" width="138" height="30" rx="4"/><text class="s" x="391" y="215" text-anchor="middle">toxicity / PII</text>
<text class="s m" x="20" y="248">Each stage is measured with a small ablation model.</text>
</svg>
<figcaption>Rules are cheap and explainable, model scores catch statistical junk, and classifiers learn a target such as quality or educational value.</figcaption>
</figure>

Concrete examples of each level:

- **Rules.** C4's line filters, Gopher's repetition thresholds (duplicate line fraction 0.30,
  duplicate paragraph fraction 0.30, top 2-gram character fraction 0.20), FineWeb's custom filters.
- **Model scores.** CCNet's Wikipedia-trained KenLM perplexity; MinHash Jaccard is also a score,
  used for dedup rather than quality.
- **Learned classifiers.** Pile-CC's fastText classifier (23.9% kept), DCLM's fastText baseline
  over a 240T-token pool (Li et al., 2024, arXiv:2406.11794), FineWeb-Edu's educational classifier.

Filtering order is not cosmetic. Dolma's web pipeline does URL and document dedup *before*
quality and content filtering, because dedup shrinks the input and saves work, and paragraph dedup
*after* filtering, because removing paragraphs breaks documents apart (Soldaini et al., 2024).

## 5. FineWeb: one source, done properly

FineWeb (Hugging Face, 2024) is the best-documented web-only recipe. It starts from 96 Common
Crawl snapshots and ends with **15 trillion tokens** under the ODC-By license (Penedo et al.,
2024, arXiv:2406.17557).

The pipeline, with the numbers from the paper:

1. **Extract from WARC** with trafilatura. Better than WET in an ablation.
2. **Base filter.** URL blocklist, fastText English at ≥ 0.65, MassiveText quality and repetition
   filters. This leaves **36T tokens** (GPT-2 tokenizer).
3. **MinHash dedup per snapshot.** 5-grams, 112 hashes in 14 bands of 8, targeting 75% similarity.
   This leaves **20T tokens**.
4. **C4 filters** except terminal punctuation (the paper found it removes about 30% of tokens for
   its gain), then **three custom filters**: lines ending in punctuation ≤ 0.12 (10.14% removed),
   duplicated-line character fraction ≥ 0.1 (12.47%), short-line fraction ≥ 0.67 (3.73%).
   Together about 22% removed.
5. **PII removal** for the public release (emails and public IPs anonymized).
6. **FineWeb-Edu.** Llama-3-70B-Instruct scored 460,000 sampled pages from 0 to 5 for educational
   value; a linear regressor on Snowflake-arctic-embed-m embeddings learned those labels (F1 82%),
   and a threshold of 3 kept **1.3T tokens**. Scoring all 15T took 6,000 H100 GPU hours.

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="FineWeb funnel: 96 snapshots, 36 trillion tokens after base filtering, 20 trillion after per-snapshot MinHash, 15 trillion after C4 and custom filters, and 1.3 trillion in FineWeb-Edu.">
<defs><marker id="r323b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">FineWeb: 96 snapshots to 15T tokens</text>
<rect class="bxa" x="40" y="40" width="400" height="30" rx="4"/>
<text class="s" x="240" y="60" text-anchor="middle">96 Common Crawl snapshots · WARC → trafilatura</text>
<path class="ln" d="M240,70 V88" marker-end="url(#r323b)"/>
<rect class="bx" x="70" y="90" width="340" height="30" rx="4"/>
<text class="s" x="240" y="110" text-anchor="middle">base filter (English ≥ 0.65, MassiveText) · 36T tokens</text>
<path class="ln" d="M240,120 V138" marker-end="url(#r323b)"/>
<rect class="bx" x="110" y="140" width="260" height="30" rx="4"/>
<text class="s" x="240" y="160" text-anchor="middle">MinHash per snapshot · 20T tokens</text>
<path class="ln" d="M240,170 V188" marker-end="url(#r323b)"/>
<rect class="bx" x="145" y="190" width="190" height="30" rx="4"/>
<text class="s" x="240" y="210" text-anchor="middle">C4 + custom filters · 15T tokens</text>
<path class="ln" d="M240,220 V238" marker-end="url(#r323b)"/>
<rect class="bxo" x="180" y="240" width="120" height="30" rx="4"/>
<text class="s ok" x="240" y="260" text-anchor="middle">FineWeb-Edu · 1.3T</text>
<text class="s m" x="20" y="298">Global dedup was tried first: it cut the oldest crawls by up to 90% and scored worse.</text>
</svg>
<figcaption>Every stage is an ablation decision; the final classifier trades size for educational quality.</figcaption>
</figure>

The most useful lesson is negative. FineWeb first deduplicated **globally** across all 96 snapshots:
processing newest to oldest removed up to 90% of the oldest data and left 4T tokens. Models trained
on it barely beat the non-deduplicated baseline. The team then compared, inside one old snapshot,
the 31B tokens that global dedup kept against the 171B it removed: the *kept* data scored worse.
Visual inspection found more ads and keyword lists in the kept set. Deduplicating each snapshot
independently gave 20T tokens and matched RefinedWeb. More dedup was not better dedup (Penedo et
al., 2024).

FineWeb-Edu also shows the payoff of a learned filter. In 1.71B-parameter ablations on 350B tokens,
MMLU rose from 33% to 37% and ARC from 46% to 57% (Penedo et al., 2024). The paper trained over
70 ablation models for about 80,000 H100 hours, one decision at a time.

## 6. Other open corpora in one table

| Dataset | Year | Size | Sources | What it is known for |
| --- | --- | --- | --- | --- |
| C4 | 2019 | ~750 GB, ~175B tokens | Common Crawl | rule-heavy cleaning, 3-sentence dedup (Raffel et al., 2020) |
| The Pile | 2020 | 825.18 GiB | 22 | diversity-first mix, local MinHash dedup (Gao et al., 2020) |
| MassiveText (Gopher) | 2021 | 10.5 TB, 2.35B docs | web, books, news, wiki | quality + repetition filters, 13-gram MinHash (Rae et al., 2021) |
| RedPajama-1T | 2023 | 1.2T tokens | 7 | open LLaMA reproduction (Together AI) |
| RefinedWeb | 2023 | ~5T tokens, 600B public | Common Crawl | aggressive web-only curation, exact substring + MinHash (Penedo et al., 2023) |
| SlimPajama | 2023 | 627B tokens | RedPajama | 1.21T → 627B after cleaning and MinHashLSH (Cerebras) |
| RedPajama-V2 | 2024 | 30T tokens | 84 snapshots | 100B docs with 40+ quality signals, exact + fuzzy dedup labels (Weber et al., 2024) |
| Dolma | 2024 | 3.06T Llama tokens | web, code, papers, books, wiki, social | transparent pipeline, Bloom-filter dedup (Soldaini et al., 2024) |
| DCLM-Pool | 2024 | 240T tokens | Common Crawl | largest public raw pool for filtering experiments (Li et al., 2024) |
| FineWeb | 2024 | 15T tokens | 96 snapshots | fully documented ablations, FineWeb-Edu 1.3T (Penedo et al., 2024) |

## 7. RedPajama: reconstructing a recipe

Meta published the LLaMA *paper* but not the data. RedPajama (Together AI, 2023) set out to
rebuild the ~1.2T-token corpus from public sources. Its seven slices, with the LLaMA estimates it
aimed at:

| Slice | RedPajama | LLaMA (estimated) |
| --- | --- | --- |
| Common Crawl (CCNet pipeline) | 878B | 852B |
| C4 | 175B | 190B |
| GitHub | 59B | 100B |
| Books | 26B | 25B |
| arXiv | 28B | 33B |
| Wikipedia | 24B | 25B |
| StackExchange | 20B | 27B |
| **Total** | **1.2T** | **1.25T** |

(Together AI, https://www.together.ai/blog/redpajama)

Reconstruction meant matching *per-slice* counts, not just the total, because the mix shapes the
model. The Common Crawl slice used the CCNet pipeline plus a classifier that selected
Wikipedia-like pages.

The project then went two ways. **SlimPajama** (Cerebras) cleaned and deduplicated RedPajama-1T with
MinHashLSH and short-document removal, cutting 49.6% of the bytes: 1.21T → **627B tokens**
(https://www.cerebras.net/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama).
**RedPajama-V2** released the opposite: **30T tokens** from 84 snapshots, not filtered, but annotated.
Each document carries 40+ quality signals (CCNet, C4, MassiveText, RefinedWeb-style heuristics,
importance-resampling scores) plus exact (Bloom filter) and fuzzy (MinHash) dedup labels, so users can
build their own filter (Weber et al., 2024, arXiv:2411.12372).

That is the open-data pattern: one project reproduces a closed recipe, the next exposes the raw
material and the measurements.

## 8. Exact deduplication

Exact dedup removes text that is literally the same, at whatever unit you choose.

- **URL level.** The same page crawled under many URLs. Dolma removed **53.2%** of documents this way over 25 snapshots (Soldaini et al., 2024).
- **Document level.** Hash the document and keep the first copy. CCNet hashes normalized paragraphs with the first 64 bits of SHA-1 and removed 70% of text (Wenzek et al., 2019). Dolma's exact document stage removed a further **14.9%** after URL dedup.
- **Paragraph or line level.** Dolma's paragraph stage tagged **18.7%** of the remaining documents as repeated. Bloom filters make this memory-cheap: a hash of each paragraph is looked up in a bitset that may return false positives but never false negatives.
- **Substring level.** A suffix array finds repeated *spans* of any length, even inside otherwise different documents.

The substring version is the interesting one. Lee et al. (2022) concatenate the whole corpus into one giant sequence, build a suffix array, and find any repeated substring of at least **k = 50 tokens**. Every repeat after the first is removed. Suffix arrays make this near-linear instead of quadratic, and the construction parallelizes by building partial arrays and merging them (Lee et al., 2022, arXiv:2107.06499).

What exact dedup catches: mirrors, license headers, copied paragraphs, the same article on ten domains, repeated boilerplate. What it misses: a page that changed one field, a near-copy with a different intro, or a translation. That is the gap MinHash fills.

Why bother? Lee et al. found that over 1% of unprompted model output was copied verbatim from training data, and that C4 contained a single 61-word English sentence repeated more than 60,000 times. Deduplicating reduced memorization and improved perplexity (Lee et al., 2022).

## 9. MinHash near-duplicate detection

Near-duplicate detection asks: are these two documents *almost* the same? Comparing every pair is quadratic, so MinHash turns each document into a small signature and LSH finds candidate pairs.

**Step 1: shingles.** Tokenize, lowercase, strip punctuation, and turn the document into the set of its n-grams (5-gram words is the common choice: FineWeb, RefinedWeb). Set A of doc A, set B of doc B.

**Step 2: Jaccard similarity.**
`J(A, B) = |A ∩ B| / |A ∪ B|` (Jaccard, 1912, as used by Lee et al., 2022).

**Step 3: MinHash signature.** Pick k hash functions. For each one, hash every shingle and keep the minimum value. The key property (Broder, 1997) is:
`P(min hash of A = min hash of B) = J(A, B)`
So with k hashes, the fraction of matching positions estimates J. More hashes, less variance.

**Step 4: LSH banding.** Split the k hashes into b bands of r rows. Two documents become a *candidate pair* if any band matches exactly. For similarity s:
`P(candidate) = 1 − (1 − s^r)^b`
The curve is an S-shape whose knee sits near `s ≈ (1/b)^(1/r)`. Raise r and the threshold rises; raise b and the curve steepens.

<figure class="dg">
<svg viewBox="0 0 480 284" role="img" aria-label="Probability that a document pair becomes an LSH candidate with 14 bands of 8 hashes. At similarity 0.70 it is 56 percent, at 0.75 it is 77 percent, at 0.80 it is 92 percent and at 0.85 it is 98.8 percent.">
<text class="h" x="20" y="22">14 bands × 8 rows: P = 1 − (1 − s⁸)¹⁴</text>
<path class="gr" d="M60,230 H440"/>
<path class="gr" d="M60,230 V50"/>
<path class="la" d="M60.0,220.4 L68.4,218.8 L76.9,217.0 L85.3,214.9 L93.8,212.6 L102.2,210.0 L110.7,207.1 L119.1,203.9 L127.6,200.3 L136.0,196.3 L144.4,192.0 L152.9,187.3 L161.3,182.1 L169.8,176.6 L178.2,170.7 L186.7,164.4 L195.1,157.7 L203.6,150.7 L212.0,143.5 L220.4,136.0 L228.9,128.4 L237.3,120.7 L245.8,113.0 L254.2,105.5 L262.7,98.1 L271.1,91.1 L279.6,84.5 L288.0,78.4 L296.4,72.9 L304.9,68.0 L313.3,63.8 L321.8,60.2 L330.2,57.3 L338.7,55.1 L347.1,53.3 L355.6,52.1 L364.0,51.2 L372.4,50.7 L380.9,50.4 L389.3,50.2 L397.8,50.1 L406.2,50.0 L414.7,50.0 L423.1,50.0 L431.6,50.0 L440.0,50.0"/>
<circle class="fa" cx="228.9" cy="128.4" r="4"/>
<circle class="fa" cx="271.1" cy="91.1" r="4"/>
<circle class="fa" cx="313.3" cy="63.8" r="4"/>
<circle class="fa" cx="355.6" cy="52.1" r="4"/>
<text class="s m" x="60" y="248" text-anchor="middle">0.5</text>
<text class="s m" x="144" y="248" text-anchor="middle">0.6</text>
<text class="s m" x="229" y="248" text-anchor="middle">0.7</text>
<text class="s m" x="313" y="248" text-anchor="middle">0.8</text>
<text class="s m" x="398" y="248" text-anchor="middle">0.9</text>
<text class="s m" x="250" y="270" text-anchor="middle">5-gram Jaccard similarity s</text>
<text class="s m" x="52" y="234" text-anchor="end">0</text>
<text class="s m" x="52" y="144" text-anchor="end">0.5</text>
<text class="s m" x="52" y="54" text-anchor="end">1</text>
<text class="s m" x="60" y="46">P(candidate)</text>
<text class="s" x="20" y="296">s = 0.70 → 56% · 0.75 → 77% · 0.80 → 92% · 0.85 → 98.8%</text>
</svg>
<figcaption>The knee is the dedup threshold: below it most pairs are ignored, above it most pairs get an exact check.</figcaption>
</figure>

**Step 5: verify and cluster.** Candidate pairs get an exact Jaccard check on the full shingle sets. Surviving pairs are joined transitively (A~B and B~C puts A, B, C in one cluster) and one document per cluster is kept.

Real settings:

| Dataset | Hashes | Bands × rows | n-gram | Target |
| --- | --- | --- | --- | --- |
| The Pile (Pile-CC, OWT2) | 10 | MinHashLSH | not stated | J ≈ 0.5 (Gao et al., 2020) |
| Gopher / MassiveText | MinHash | MinHash | 13 | J > 0.8 (Rae et al., 2021) |
| RefinedWeb | 9,000 | 20 × 450 | 5 | aggressive near-dup (Penedo et al., 2023) |
| FineWeb | 112 | 14 × 8 | 5 | ≥ 75% (Penedo et al., 2024) |
| SlimPajama | MinHashLSH | MinHashLSH | not stated | cleanup (Cerebras) |

With FineWeb's 14 × 8, the match probability is 56% at s = 0.70, 77% at 0.75, 92% at 0.80 and 98.8% at 0.85. RefinedWeb's 9,000 hashes give a much steeper curve at far higher compute cost (Penedo et al., 2024).

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="Two documents differing by one word: an exact hash sees different values and keeps both, while MinHash sees high 5-gram overlap above 0.75 and drops one.">
<defs><marker id="r323c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Exact misses it, MinHash catches it</text>
<rect class="bx" x="20" y="38" width="220" height="40" rx="5"/>
<text class="s" x="30" y="55">Doc A: rover landed in crater.</text>
<text class="s" x="30" y="71">Its solar panel opened.</text>
<rect class="bx" x="240" y="38" width="220" height="40" rx="5"/>
<text class="s" x="250" y="55">Doc B: rover landed in crater.</text>
<text class="s" x="250" y="71">Its solar panel opened fully.</text>
<text class="s m" x="240" y="94" text-anchor="middle">one word added</text>
<rect class="bxw" x="30" y="112" width="190" height="34" rx="5"/>
<text class="s" x="125" y="133" text-anchor="middle">SHA-256(A) ≠ SHA-256(B)</text>
<path class="lw" d="M220,129 H250" marker-end="url(#r323c)"/>
<text class="s wa" x="258" y="133">keep both</text>
<rect class="bxo" x="30" y="176" width="190" height="34" rx="5"/>
<text class="s" x="125" y="197" text-anchor="middle">5-gram Jaccard above 0.75</text>
<path class="lo" d="M220,193 H250" marker-end="url(#r323c)"/>
<text class="s ok" x="258" y="197">drop one</text>
<text class="s m" x="20" y="234">Exact dedup removes copies; MinHash removes near-copies.</text>
</svg>
<figcaption>One changed word breaks an exact hash but barely moves the shingle-set Jaccard, so only the fuzzy method finds this pair.</figcaption>
</figure>

Failure modes to watch:

- **Threshold too low.** Over-dedup deletes good, merely similar text. FineWeb's global-dedup experiment is the cautionary tale.
- **Threshold too high.** Near-copies survive and the model memorizes them.
- **Short documents.** A few shingles make Jaccard noisy; set a minimum length or skip them.
- **Boilerplate dominates.** Nav bars can make unrelated pages look similar; extract main text first (RefinedWeb normalizes aggressively before shingling).
- **Transitive drift.** Chain A~B~C can merge documents that are not similar to each other. Some pipelines cap cluster size or require a stronger link.

## 10. How much data is enough?

Chinchilla's result: for a fixed compute budget, scale parameters and tokens together, roughly **20 tokens per parameter** (70B parameters, 1.4T tokens) (Hoffmann et al., 2022). Since then deliberate *over-training* has become normal, because a smaller model trained on more tokens is cheaper to serve: Llama 2 used 2T tokens, Llama 3 used 15T. When unique data runs short, repeating helps for a while: up to **4 epochs** of repeated data gives negligible loss change versus unique data (Muennighoff et al., 2023, arXiv:2305.16264). Quality can substitute for quantity: FineWeb-Edu's 1.3T filtered tokens beat much larger unfiltered sets on MMLU and ARC in FineWeb's ablations.

## 11. Practical checklist

- Start from WARC, not WET, if quality matters.
- Dedup exact first (URL, document, paragraph), then fuzzy; per snapshot before global.
- Ablate every filter with a small model and a fixed token budget.
- Keep a held-out set and decontaminate it with n-gram overlap.
- Track tokens per source, not just the total, and check the tokenizer used for every count.
- Record provenance, license, and PII handling for each source.
- Repeat data only after measuring the repeat-epoch curve.

## Recall

1. Why can a dataset be "clean" and still train a worse model?
2. What is the difference between exact substring dedup and MinHash dedup?
3. Why can global deduplication hurt performance?

<details><summary>Answers</summary>

1. Cleaning removes junk and duplicates, but over-aggressive filters can remove high-quality long-tail text. FineWeb's global dedup kept the worse half of an old snapshot, and C4's terminal-punctuation rule removes about 30% of tokens. Every filter is a hypothesis that needs an ablation.
2. Exact substring dedup finds identical spans (for example, any repeat of 50+ tokens via a suffix array) and removes all but one. MinHash compares sets of n-grams by estimated Jaccard similarity, so it also catches copies with small edits, at the cost of a tunable threshold and false positives/negatives.
3. It removes documents that are similar to something in another snapshot, which can delete good unique text while keeping the duplicates that happen to be newest. FineWeb measured this: the kept 10% of an old crawl scored worse than the removed 90%.

</details>

## Sources

- Common Crawl, Get Started — https://commoncrawl.org/get-started ; Overview — https://commoncrawl.org/overview ; FAQ — https://commoncrawl.org/faq
- Raffel et al., 2020, *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (C4) — https://arxiv.org/abs/1910.10683 ; C4 on TFDS — https://www.tensorflow.org/datasets/catalog/c4
- Gao et al., 2020, *The Pile: An 800GB Dataset of Diverse Text for Language Modeling* — https://arxiv.org/abs/2101.00027
- Wenzek et al., 2019, *CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data* — https://arxiv.org/abs/1911.00359
- Penedo et al., 2023, *The RefinedWeb Dataset for Falcon LLM* — https://arxiv.org/abs/2306.01116
- Penedo et al., 2024, *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale* — https://arxiv.org/abs/2406.17557
- Lee et al., 2022, *Deduplicating Training Data Makes Language Models Better* — https://arxiv.org/abs/2107.06499
- Broder, 1997, *On the resemblance and containment of documents* ; MinHash background — https://en.wikipedia.org/wiki/MinHash
- Together AI, *RedPajama* blog — https://www.together.ai/blog/redpajama ; RedPajama-V2 repository — https://github.com/togethercomputer/RedPajama-Data
- Weber et al., 2024, *RedPajama: an Open Dataset for Training Large Language Models* — https://arxiv.org/abs/2411.12372
- Cerebras, *SlimPajama: A 627B token, cleaned and deduplicated version of RedPajama* — https://www.cerebras.net/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama
- Rae et al., 2021, *Scaling Language Models: Methods, Analysis & Insights from Training Gopher* — https://arxiv.org/abs/2112.11446
- Soldaini et al., 2024, *Dolma: an Open Corpus of Three Trillion Tokens* — https://arxiv.org/abs/2402.00159
- Li et al., 2024, *DataComp-LM: In search of the next generation of training sets for language models* (DCLM) — https://arxiv.org/abs/2406.11794
- Touvron et al., 2023, *LLaMA: Open and Efficient Foundation Language Models* — https://arxiv.org/abs/2302.13971 ; *Llama 2* — https://arxiv.org/abs/2307.09288
- Dubey et al., 2024, *The Llama 3 Herd of Models* — https://arxiv.org/abs/2407.21783
- Hoffmann et al., 2022, *Training Compute-Optimal Large Language Models* (Chinchilla) — https://arxiv.org/abs/2203.15556
- Muennighoff et al., 2023, *Scaling Data-Constrained Language Models* — https://arxiv.org/abs/2305.16264
- Chowdhery et al., 2022, *PaLM: Scaling Language Modeling with Pathways* — https://arxiv.org/abs/2204.02311
- OLMo 2 team, 2025, *2 OLMo 2 Furious* — https://arxiv.org/abs/2501.00656
- Brown et al., 2020, *Language Models are Few-Shot Learners* (GPT-3) — https://arxiv.org/abs/2005.14165
- pretrain-index, CC0 source map consulted for this note — https://github.com/Sudhendra/pretrain-index
