# 02. Milestones

Nine steps, about 15 hours in total. Each one ends with a check you can run. Do not start the next step while the check fails: later numbers are built on earlier tables, and a wrong table gives confident nonsense.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Nine milestones on a vertical timeline: setup, ingest, retrieval, index, rerank, answer, generators, recommender and bandit, then report.">
<path class="gr" d="M40,24 V354"/>
<rect class="bx" x="28" y="24" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="41" text-anchor="middle">0</text>
<text class="s" x="66" y="41">setup and data card</text>
<text class="s m" x="460" y="41" text-anchor="end">1 h</text>
<rect class="bxa" x="28" y="62" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="79" text-anchor="middle">1</text>
<text class="s" x="66" y="79">ingest, redact, resolve, chunk</text>
<text class="s m" x="460" y="79" text-anchor="end">2 h</text>
<rect class="bxa" x="28" y="100" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="117" text-anchor="middle">2</text>
<text class="s" x="66" y="117">retrievers and honest metrics</text>
<text class="s m" x="460" y="117" text-anchor="end">2 h</text>
<rect class="bxa" x="28" y="138" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="155" text-anchor="middle">3</text>
<text class="s" x="66" y="155">the index dial</text>
<text class="s m" x="460" y="155" text-anchor="end">1.5 h</text>
<rect class="bxa" x="28" y="176" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="193" text-anchor="middle">4</text>
<text class="s" x="66" y="193">learn to rerank</text>
<text class="s m" x="460" y="193" text-anchor="end">2 h</text>
<rect class="bxa" x="28" y="214" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="231" text-anchor="middle">5</text>
<text class="s" x="66" y="231">answer with evidence or refuse</text>
<text class="s m" x="460" y="231" text-anchor="end">2 h</text>
<rect class="bxa" x="28" y="252" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="269" text-anchor="middle">6</text>
<text class="s" x="66" y="269">generator families, judged</text>
<text class="s m" x="460" y="269" text-anchor="end">1.5 h</text>
<rect class="bxa" x="28" y="290" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="307" text-anchor="middle">7</text>
<text class="s" x="66" y="307">recommender and bandit</text>
<text class="s m" x="460" y="307" text-anchor="end">2 h</text>
<rect class="bxo" x="28" y="328" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="345" text-anchor="middle">8</text>
<text class="s" x="66" y="345">report, tests, reproduce</text>
<text class="s m" x="460" y="345" text-anchor="end">1 h</text>
</svg>
<figcaption>The order is deliberate: clean before index, index before rank, rank before answer, answer before you judge a generator. The last step is not optional.</figcaption>
</figure>

## M0: Setup and data card (1 h)

**Build.** Generate the data. Create a package `desk/` with `text.py`, `corpus.py`, `cli.py` and an empty test folder. Pin the requirements. Add a `.gitignore` for `data/`, `outputs/` and caches.

**Done check.**

```bash
python make_corpus.py --out data
python -m desk.cli --data data
python -m pytest -q
```

The CLI runs, prints four row counts and exits 0. Pytest collects, even with zero tests.

**Trap.** Starting with the retriever. You cannot evaluate a retriever before you can load and count a row.

## M1: Ingest, redact, resolve, chunk (2 h)

**Build.** A reader for the JSONL and CSV that parses rows into typed objects (`Article`, `Ticket`, `Chunk`). One audit function that counts every defect it knows about. Redaction of emails, phones, cards, SSNs and URLs, applied to articles and tickets before anything is indexed. Entity resolution of near-duplicate articles with Jaccard on stemmed tokens, newest copy wins. Sentence-aware chunking that keeps offsets into each chunk.

**Done check.** These are assertions, not eyeballing:

- `articles_read == articles_kept + articles_merged` and the same for tickets.
- `grep -c "jane.doe@example.com" outputs/clean_articles.jsonl` prints 0, and so does the card number.
- For every chunk and every sentence span: `chunk.text[start:end] == sentence`.
- The dedupe report lists seven merged pairs and the kept id is always the newest `updated_at`.
- Running twice gives the same counts.

**Trap.** Redacting after chunking, or only in the answer. The index still holds the email, and the index is what gets searched. Redact at the edge.

## M2: Retrievers and an honest comparison (2 h)

**Build.** Three rankers over chunks: BM25 (write the formula, do not import it), a dense encoder, and a fusion of the two. For the dense side, either download a small sentence encoder or build LSA: TF-IDF, truncated SVD, L2-normalize. The offline path is not a toy; it is the baseline the fancy one must beat. Map chunk ranks to article ranks by keeping the first occurrence of each article. Score with recall@5, MRR and nDCG@5 per query.

**Done check.**

- One table with a row per retriever: mean recall@5 with a bootstrap interval, MRR, nDCG@5.
- A paired bootstrap of hybrid minus each single retriever. Report the interval, not just the mean.
- The same table sliced by `segment` and by `query_type`.
- One sentence that says which retriever wins where, and one that says where the data is too small to tell.

**Trap.** Comparing a tuned retriever with an untuned one, or reporting one number from one split. The paired interval on the same queries is the only fair comparison.

## M3: The index dial (1.5 h)

**Build.** IVF over the dense vectors: k-means centroids, an inverted list per centroid, a probe parameter. Add two knobs: int8 scalar codes, and a metadata filter (product) applied to candidate ids. Measure recall@5 against exact search and milliseconds per query.

**Done check.**

- A table: `nprobe` in 1, 2, 4, 8, times `int8` false/true, with recall@5 and ms/query.
- The knee is named: the smallest `nprobe` where recall is within one point of exact.
- A filtered query returns only ids of the allowed product, asserted in a test.
- One paragraph: what you would set in production and why.

**Trap.** Reporting latency without saying what it was measured on, or comparing quantized recall against a different `nprobe` than the float one.

## M4: Learn to rerank (2 h)

**Build.** A feature row per (query, chunk): BM25 score, dense cosine, character-trigram cosine, title overlap, product match, recency, status, length, click prior, phrase hit and best sentence overlap. Train a pairwise logistic ranker (RankNet) on the `dev` queries only: positive chunks are gold-article chunks, negatives are the top non-gold chunks. Score the `test` queries with it.

**Done check.**

- `filter+rerank` beats `hybrid+filter` on nDCG@5 or MRR, with a paired interval. If it does not, say so and keep the simpler system.
- No feature reads `gold_article`, `gold_sentences`, `gold_issue` or the eval file. A reviewer should be able to check that in one read.
- The weights are printed and the top three are explained in plain words.

**Trap.** Training on test queries, or on negatives that the retriever would never return. The ranker only learns to reorder what retrieval gives it.

## M5: Answer with evidence or refuse (2 h)

**Build.** For each query: retrieve 20, rerank 8, pick the best sentence from the best chunk, and return it with the article id as citation. Strip the `Fix:` prefix for display. Refuse when the evidence is weak. Calibrate the abstention threshold on `dev` only: a small logistic model on evidence signals, or a fixed rule, but the operating point is chosen before you look at `test`.

**Done check.**

- The threshold and the dev numbers (answered answerable, refused unanswerable) are written in the report before the test run.
- On `test`: answer accuracy, citation precision, refusal rate on unanswerable queries.
- Every non-refused answer has exactly one citation, and every number in the answer appears in the cited article. A test asserts this over all answers.
- Two examples in the report: one good answer, one refusal, with the question and the evidence.

**Trap.** Answering everything and calling the unanswerable misses "a limitation". A desk that never refuses cannot be trusted with a citation.

## M6: Generator families and their evaluation (1.5 h)

**Build.** Three generators behind one interface: extractive (the chosen sentence), template (title plus the sentence plus one safe extra sentence), and bigram (counts from the article sentences, greedy decode). Put every output through the same guard: every number and almost every content word must exist in the cited evidence, or the output falls back to the extractive sentence.

**Done check.**

- One table: accuracy, citation precision, refusal rate, guard fallback rate, mean words, distinct-2, for each generator.
- The bigram model's perplexity on held-out article sentences, next to its accuracy. Fluency is not faithfulness.
- A verdict: which generator ships, and what would have to be true for the bigram one to be useful.

**Trap.** Judging generation by fluency, or by one cherry-picked output. The guard fallback rate is the interesting number: a generator that is rejected half the time is a generator that has not learned the task.

## M7: Recommender and bandit (2 h)

**Build.** Two pieces of feedback learning:

- **Recommender.** Build a user-by-article implicit matrix from clicks. Fit ALS (confidence `1 + alpha * clicks`). Evaluate leave-one-out: hold out one clicked article per user, exclude it from training, rank the rest. Compare with popularity. Slice by light and heavy users.
- **Bandit.** Replay the eval queries. Each round: pick a retriever with Thompson sampling (Beta per arm, optionally per product), observe a graded reward (1.0 at rank 1, 0.6 at 2, 0.4 at 3, 0.2 at 4-5), and compare cumulative regret with epsilon-greedy, a fixed policy and the best arm per context in hindsight.

**Done check.**

- The recommender table has ALS and popularity on the same users, and the held-out item was excluded from training. Say in one sentence whether ALS earned its complexity.
- The bandit figure or table has final regret for each strategy and names the best arm per context.
- One caveat sentence: rewards come from the offline eval set, not from real users.

**Trap.** Letting the held-out click leak into training. That is the difference between a 0.9 and a 0.1 nDCG, and the 0.9 is a lie.

## M8: Report, tests, reproduce (1 h)

**Build.** At least one test per module: a PII removal, a dedupe winner, a chunk offset, a BM25 known order, an IVF filter, a ranker direction, a guard rejection, a known nDCG, a bootstrap sign. A README with the run command. A report that opens with the decision and the five questions.

**Done check.**

```bash
rm -rf /tmp/repro && cp -r . /tmp/repro
cd /tmp/repro && rm -rf data outputs
python ../starter/make_corpus.py --out data
python -m desk.cli --data data --out outputs
diff -r outputs /path/to/your/first/outputs
python -m pytest -q
```

Everything except the latency column is identical. Latency is a measurement, not a value; say so instead of pretending it reproduces.

**Trap.** "It works on my machine, with my data." Regenerate in a fresh folder and diff.

## Definition of done

- ☐ One command regenerates the data; one command runs the whole desk.
- ☐ Every dropped or merged row is counted, with a reason.
- ☐ Retrieval has a point estimate and an interval per policy, plus slices.
- ☐ The index has a recall-versus-latency table and a production choice.
- ☐ The reranker and the recommender are evaluated on held-out data with no leakage.
- ☐ Answers cite, refuse, and pass a grounding guard.
- ☐ Three generator families compared, not one.
- ☐ PII is provably absent from the index.
- ☐ Tests pass and a fresh rerun gives identical metrics.

Then grade it: [03. Rubric](03-rubric.html).
