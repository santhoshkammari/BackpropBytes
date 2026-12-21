# 04. The reference solution

The complete answer lives in `content/deepdives/retrieval-capstone/solution/`: a small `desk` package, thirty tests, and a CLI that writes the report, the answers, the metrics and the index benchmark. Read it only after your own numbers exist.

```bash
cd solution
python ../starter/make_corpus.py --out data
python -m desk.cli --data data --out outputs
python -m pytest -q
```

## The package

```text
solution/
├── desk/
│   ├── text.py        normalize, tokens, stems, sentences, redact, spellfix
│   ├── corpus.py      load, audit, dedupe, chunk, graph
│   ├── index.py       BM25, LSA, RRF, IVF (int8, filters)
│   ├── rank.py        features, pairwise ranker, ALS
│   ├── answer.py      sentence choice, abstention, generators, guard
│   ├── evaluate.py    recall, MRR, nDCG, bootstrap, slices, kappa
│   ├── bandit.py      Thompson sampling replay
│   └── cli.py         argparse entry point, one report
├── tests/             30 tests
└── requirements.txt
```

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Module layers: text and corpus at the bottom; index and rank in the middle; answer and evaluate at the top; cli orchestrates all of them.">
<defs><marker id="c11d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="200" width="130" height="44" rx="6"/>
<text class="s" x="85" y="220" text-anchor="middle">text</text>
<text class="s m" x="85" y="236" text-anchor="middle">edge rules</text>
<rect class="bx" x="170" y="200" width="130" height="44" rx="6"/>
<text class="s" x="235" y="220" text-anchor="middle">corpus</text>
<text class="s m" x="235" y="236" text-anchor="middle">audit, chunk</text>
<rect class="bx" x="320" y="200" width="140" height="44" rx="6"/>
<text class="s" x="390" y="220" text-anchor="middle">evaluate</text>
<text class="s m" x="390" y="236" text-anchor="middle">metrics, intervals</text>
<rect class="bxa" x="20" y="122" width="130" height="44" rx="6"/>
<text class="s" x="85" y="142" text-anchor="middle">index</text>
<text class="s m" x="85" y="158" text-anchor="middle">BM25, LSA, IVF</text>
<rect class="bxa" x="170" y="122" width="130" height="44" rx="6"/>
<text class="s" x="235" y="142" text-anchor="middle">rank</text>
<text class="s m" x="235" y="158" text-anchor="middle">RankNet, ALS</text>
<rect class="bxa" x="320" y="122" width="140" height="44" rx="6"/>
<text class="s" x="390" y="142" text-anchor="middle">answer</text>
<text class="s m" x="390" y="158" text-anchor="middle">generators, guard</text>
<path class="ln" d="M85,200 V168" marker-end="url(#c11d)"/>
<path class="ln" d="M235,200 V168" marker-end="url(#c11d)"/>
<path class="ln" d="M390,200 V168" marker-end="url(#c11d)"/>
<rect class="bxo" x="90" y="40" width="300" height="44" rx="6"/>
<text class="s" x="240" y="66" text-anchor="middle">cli: run every stage, write one report</text>
<path class="ln" d="M85,122 V86" marker-end="url(#c11d)"/>
<path class="ln" d="M235,122 V86" marker-end="url(#c11d)"/>
<path class="ln" d="M390,122 V86" marker-end="url(#c11d)"/>
</svg>
<figcaption>Three layers and one orchestrator: the CLI knows about argparse, not about SVD. Each module has one job and a test that fails if the job is done wrong.</figcaption>
</figure>

| Module | Job |
| - | - |
| `text.py` | Normalise once, split sentences with offsets, tokenise and stem, redact PII, repair typos against a vocabulary |
| `corpus.py` | Typed rows, the audit table, entity resolution of articles, sentence-aware chunks, the document graph |
| `index.py` | BM25 (written out), LSA via truncated SVD, reciprocal-rank fusion, IVF with probes, int8 codes and filters |
| `rank.py` | Eleven reranking features, pairwise logistic ranker, implicit ALS recommender |
| `answer.py` | Two-stage evidence choice, calibrated abstention, three generator families, one grounding guard |
| `evaluate.py` | recall@k, MRR, nDCG, bootstrap intervals, paired bootstrap, slices, kappa |
| `bandit.py` | Thompson sampling and baselines in a replay simulation |
| `cli.py` | The stages, the files, the report |

## What it found

### The corpus is smaller after cleaning, not bigger

The audit read 37 articles and 510 ticket rows. Seven article pairs were near-duplicates (Jaccard 0.61 to 0.72; every other pair was below 0.36, so the threshold has a wide margin), which left **30 articles and 30 chunks**. PII redaction removed **32 spans from articles** and **6 from tickets**: 28 of the article spans were phone-like strings, the rest emails, a card, an SSN and a URL. The ticket file had 10 repeated ids, 5 empty bodies, 3 giant bodies, 4 future dates, 10 missing plans and 8 tickets whose product label disagreed with the article they resolved to.

That product disagreement is the one that matters: if you trust the ticket label, you train the filter on the wrong field. The article is the source of truth.

### Retrieval: the filter is the win, not the fusion

Test split: 40 answerable queries. Intervals are bootstrap 95% over queries.

| Policy | recall@5 | MRR | nDCG@5 |
| - | -: | -: | -: |
| BM25 | 0.950 [0.875, 1.000] | 0.837 | 0.863 |
| dense (LSA) | 0.925 [0.825, 1.000] | 0.839 | 0.855 |
| hybrid (RRF) | 0.925 [0.825, 1.000] | 0.837 | 0.853 |
| hybrid + product filter | 0.975 [0.925, 1.000] | 0.890 | 0.908 |
| filter + rerank | **1.000 [1.000, 1.000]** | **0.910** | **0.933** |

The honest reading: with 40 queries, recall@5 is saturated for every policy and the intervals are wide. Hybrid fusion did **not** beat BM25 here, and that is a result, not a bug: the corpus is small and the queries share vocabulary with the articles. The product filter is the largest single step, because the query already says which product it is about and half the corpus is other products. The learned reranker adds the last 2.5 points, and the paired interval `[+0.000, +0.075]` just touches zero, so "it helps" is not yet proven at this size.

Slices (hybrid + filter): enterprise 1.000, free 0.950; lexical 1.000, paraphrase 0.950. The free segment is the one with typos, and it is one query behind. The obvious mitigation, snapping unknown words to the closest vocabulary word by character trigrams, was tried and **did not help**: BM25 recall on the free segment stayed at 0.900 and the enterprise segment dropped from 1.000 to 0.950, because a wrong nearest word is worse than a typo the stemmer already handles. Negative results go in the report too.

### The index dial has a knee

30 vectors, IVF with 8 lists, recall@5 against exact search:

| nprobe | float recall | int8 recall |
| -: | -: | -: |
| 1 | 0.400 | 0.400 |
| 2 | 0.665 | 0.650 |
| 4 | 0.945 | 0.875 |
| 8 | 1.000 | 0.915 |

At `nprobe=4` you recover almost everything; `nprobe=8` is exact but costs the most. int8 codes lose 7 points of recall at `nprobe=4` and halve nothing in latency at this size (0.02 to 0.05 ms per query), because 30 vectors are too few for memory bandwidth to matter. On a million vectors the trade would look different; say that instead of pretending the toy benchmark transfers.

### The recommender earns its complexity, barely

Leave-one-out over 65 users, held-out click excluded from training:

| Model | nDCG@5 | hit@5 |
| - | -: | -: |
| ALS | 0.161 | 0.246 |
| popularity | 0.121 | 0.200 |

ALS wins by 4 points of nDCG. That is a small margin on 65 users with position-biased clicks, and the heavy-user slice has only 3 users, so the slice table is a warning, not a finding. The honest verdict: the latent factors capture a little of the customer's product preference, and a real deployment would need more data and a debiased click model before trusting it.

### The answer is extractive, the guard is the story

Test split, abstention threshold 0.5 chosen on `dev` (where it answered 100% of answerable and refused 100% of unanswerable queries):

| Generator | accuracy | citation precision | refuses unanswerable | guard fallbacks | mean words | distinct-2 |
| - | -: | -: | -: | -: | -: | -: |
| extractive | 0.820 | 0.800 | 1.000 | 0.000 | 7.2 | 0.583 |
| template | 0.820 | 0.800 | 1.000 | 0.000 | 16.7 | 0.537 |
| bigram | 0.620 | 0.800 | 1.000 | 0.580 | 6.1 | 0.627 |

The bigram generator is the most "diverse" and the least correct: 58% of its outputs fail the guard and fall back to the extractive sentence. That is the lesson of the generative-evaluation section in one table: fluency metrics (distinct-2) rank it first, and faithfulness metrics rank it last. The template generator doubles the length and buys nothing. **The extractive generator ships.**

Citation precision of 0.800 means one answer in five cites the wrong article even though the answer sounds right. That is the next thing to fix, not a rounding error.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Answer flow: 20 chunks retrieved, 8 reranked, one sentence chosen, an abstention check, a generator, and a grounding guard that falls back to the extractive sentence or refuses.">
<defs><marker id="c11e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="130" height="40" rx="6"/>
<text class="s" x="85" y="45" text-anchor="middle">30 chunks</text>
<path class="ln" d="M150,40 H188" marker-end="url(#c11e)"/>
<rect class="bx" x="190" y="20" width="130" height="40" rx="6"/>
<text class="s" x="255" y="45" text-anchor="middle">top 20, fused</text>
<path class="ln" d="M320,40 H358" marker-end="url(#c11e)"/>
<rect class="bx" x="360" y="20" width="100" height="40" rx="6"/>
<text class="s" x="410" y="45" text-anchor="middle">rerank 8</text>
<path class="ln" d="M410,60 V92" marker-end="url(#c11e)"/>
<rect class="bx" x="330" y="94" width="160" height="40" rx="6"/>
<text class="s" x="410" y="119" text-anchor="middle">best sentence</text>
<path class="ln" d="M330,114 H290" marker-end="url(#c11e)"/>
<rect class="bxw" x="170" y="94" width="118" height="40" rx="6"/>
<text class="s" x="229" y="112" text-anchor="middle">abstain?</text>
<text class="s m" x="229" y="127" text-anchor="middle">calibrated p</text>
<path class="ln" d="M170,114 H130" marker-end="url(#c11e)"/>
<rect class="bxa" x="20" y="94" width="108" height="40" rx="6"/>
<text class="s" x="74" y="112" text-anchor="middle">generator</text>
<text class="s m" x="74" y="127" text-anchor="middle">3 families</text>
<path class="ln" d="M229,134 V170" marker-end="url(#c11e)"/>
<text class="s wa" x="236" y="160">low p</text>
<rect class="bxw" x="160" y="172" width="150" height="34" rx="6"/>
<text class="s" x="235" y="193" text-anchor="middle">refuse, escalate</text>
<path class="ln" d="M74,134 V170" marker-end="url(#c11e)"/>
<rect class="bxo" x="20" y="172" width="120" height="34" rx="6"/>
<text class="s" x="80" y="193" text-anchor="middle">grounding guard</text>
<path class="ln" d="M140,189 H158" marker-end="url(#c11e)"/>
<path class="ln" d="M80,206 V228 H240" marker-end="url(#c11e)"/>
<rect class="bx" x="242" y="214" width="218" height="28" rx="6"/>
<text class="s" x="351" y="232" text-anchor="middle">fallback: the extractive sentence</text>
</svg>
<figcaption>Two decisions, not one: whether there is evidence at all (abstention), and whether the generated text stays inside it (the guard). The guard is why the template and bigram generators cannot ship a number that is not in the article.</figcaption>
</figure>

### Exploration is honest about losing

Replay of 800 rounds over the 80 answerable queries, graded reward by rank of the gold article:

| Strategy | final regret |
| - | -: |
| Thompson sampling | 5.8 |
| epsilon-greedy (0.1) | 5.4 |
| fixed hybrid | 6.0 |
| best arm per product, in hindsight | 0.0 |

The best arm per product in hindsight was BM25 for auth and sync, hybrid for billing and dense for export. Thompson sampling did **not** beat a dumb epsilon-greedy on this replay: with 80 queries and graded rewards, the Beta posteriors are noisy and optimism costs a few rounds. The hindsight row is an upper bound, not a policy you can deploy. This is what a small offline reward set buys you: a sanity check on the machinery, not a decision.

## The choices worth defending

- **LSA instead of a downloaded encoder.** It needs no network, is deterministic, and is a real dense representation (truncated SVD of TF-IDF). It is also linear, so it cannot capture synonyms that never co-occur. The guide says so, and the first upgrade is a small sentence encoder behind the same interface.
- **Recall is saturated; report top-1 metrics.** With 40 queries, recall@5 cannot separate the retrievers. MRR and nDCG can, and the paired bootstrap keeps the comparison honest.
- **The filter is metadata, not magic.** Product comes from the query, and the corpus really is partitioned by it. A filter on a field that is wrong in 8 tickets would be a different story, which is why the audit comes first.
- **No leakage in the recommender.** The held-out click is removed from the ALS training matrix, not just from the candidate list. This is the difference between an honest 0.16 and a fake 0.9.
- **Abstention is calibrated, then frozen.** The threshold is chosen on `dev` and written into the report before the test run. Choosing it after looking at the test set is the most common way a RAG demo lies.
- **The guard counts its own fallbacks.** A generator that is grounded 100% of the time because it always falls back is a generator that is not working, and the 0.580 column says so.

## What I would do next

1. Swap LSA for a real sentence encoder (`all-MiniLM-L6-v2` or a domain model) and rerun the same table. The interface does not change.
2. Add a cross-encoder reranker; the pairwise ranker here only sees eleven hand features.
3. Grow the eval set to a few hundred queries so the intervals shrink and the segment gap becomes measurable.
4. Debias the clicks with position-based weights before trusting the recommender.
5. Turn the bandit replay into a small live A/B if there is traffic; until then, keep calling it a simulation.

None of these change the shape of the project; they change the size of the error bars. That is what "done" means here: the pipeline, the guard and the report are in place, and the remaining work is measurement.
