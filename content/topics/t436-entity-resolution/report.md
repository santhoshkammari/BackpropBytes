# 436 — Entity resolution

**Part:** 11 Retrieval, Search & Generative Models
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Entity resolution (ER), also called record linkage, deduplication or merge-purge, is the task of deciding which records refer to the same real-world entity and then grouping them. Two settings: *deduplication* (one table against itself) and *record linkage* (two or more tables against each other). Every customer list, supplier database, sanctions list and government register has duplicates: "Bob Roberts, 1600 Pennsylvania Ave" and "Robert Roberts, 1600 Pensylvannia Avenue" are one person.

The pipeline is always the same shape:

1. **Profile and standardize** the data (case, punctuation, phone format, address parse).
2. **Block**: use a cheap key to discard the pairs that cannot match.
3. **Compare** fields with a comparator (exact, edit distance, Jaro-Winkler, embedding).
4. **Classify** each pair as match / possible match / non-match.
5. **Cluster** the match pairs into entities.
6. **Review** the uncertain band and measure the result.

The first hard fact is the pair count. `n` records give `n(n-1)/2` pairs: 1,000 records give 499,500 pairs, 1M records give about 500 billion, 10M give about 50 trillion. No matcher can score that, which is why blocking is not an optimization but a required stage.

<figure class="dg">
<svg viewBox="0 0 460 280" role="img" aria-label="Nine records split into three blocks of three by last name. Each block compares its three records pairwise, nine comparisons in total, while records in different blocks are never compared: 36 pairs become 9.">
<rect class="bxa" x="30" y="50" width="120" height="140" rx="8"/>
<rect class="bxa" x="170" y="50" width="120" height="140" rx="8"/>
<rect class="bxa" x="310" y="50" width="120" height="140" rx="8"/>
<text class="s" x="90" y="72" text-anchor="middle">key: Patel</text>
<text class="s" x="230" y="72" text-anchor="middle">key: Kim</text>
<text class="s" x="370" y="72" text-anchor="middle">key: Okafor</text>
<circle class="fa" cx="62" cy="110" r="7"/>
<circle class="fa" cx="118" cy="110" r="7"/>
<circle class="fa" cx="90" cy="150" r="7"/>
<path class="gr" d="M69,110 H111"/>
<path class="gr" d="M67,116 L86,143"/>
<path class="gr" d="M113,116 L94,143"/>
<circle class="fa" cx="202" cy="110" r="7"/>
<circle class="fa" cx="258" cy="110" r="7"/>
<circle class="fa" cx="230" cy="150" r="7"/>
<path class="gr" d="M209,110 H251"/>
<path class="gr" d="M207,116 L226,143"/>
<path class="gr" d="M253,116 L234,143"/>
<circle class="fa" cx="342" cy="110" r="7"/>
<circle class="fa" cx="398" cy="110" r="7"/>
<circle class="fa" cx="370" cy="150" r="7"/>
<path class="gr" d="M349,110 H391"/>
<path class="gr" d="M347,116 L366,143"/>
<path class="gr" d="M393,116 L374,143"/>
<text class="s m" x="90" y="180" text-anchor="middle">3 records → 3 pairs</text>
<text class="s m" x="230" y="180" text-anchor="middle">3 records → 3 pairs</text>
<text class="s m" x="370" y="180" text-anchor="middle">3 records → 3 pairs</text>
<text class="s" x="230" y="220" text-anchor="middle">all pairs: 36 · after blocking: 9</text>
<text class="s m" x="230" y="242" text-anchor="middle">reduction ratio = 75%</text>
<text class="s m" x="230" y="264" text-anchor="middle">pair completeness = true matches kept / all true matches</text>
</svg>
<figcaption>A block key buys fewer comparisons with a risk of missed matches: every pair inside a block is compared, nothing across blocks is.</figcaption>
</figure>

## 1. The Fellegi-Sunter framework

The canonical probabilistic model is Fellegi and Sunter (JASA, 1969), which formalizes the intuition that some field agreements are more telling than others.

**Setup.** We compare pairs `(a, b)` from files `A × B`. For each pair we observe a comparison vector `γ = (γ1, …, γK)`, one entry per field (agree / disagree, or several levels). The true match status is hidden.

**The two probabilities.** For field `k`:

- `m_k = P(agree on k | the pair is a match)` — how well the field survives real-world variation.
- `u_k = P(agree on k | the pair is not a match)` — how often the field agrees by chance.

Assuming the field comparisons are conditionally independent given the match status, `m(γ) = ∏ m_k` and `u(γ) = ∏ u_k`.

**The weight.** The likelihood ratio is `m(γ) / u(γ)`, and in log base 2 each field contributes

- agreement: `log2(m_k / u_k)`
- disagreement: `log2((1 - m_k) / (1 - u_k))`

so a pair's match weight is just a sum of per-field weights. A rare value agreeing (`u` small) earns a lot; a common value agreeing earns little. That is the term-frequency effect.

**The decision rule.** Two thresholds `λ < μ` split the weight axis into three regions:

- `W > μ`: declare match
- `W < λ`: declare non-match
- otherwise: clerical review

The thresholds are chosen from the error costs and the prior match rate, not at probability 0.5. The model is optimal in the Neyman-Pearson sense: for a fixed false-match rate, the likelihood-ratio ordering gives the smallest false-non-match rate.

**Posterior.** With prior match probability `p`, `P(match | γ) = p·m / (p·m + (1-p)·u)`. In log2 odds this is `prior log-odds + W`, and with a 1:1 prior it collapses to `2^W / (1 + 2^W)`.

**Estimation.** `u` is estimated from a random sample of pairs (nearly all non-matches), or from value frequencies. `m` is the hard one: Winkler's EM treats match status as latent and iterates between expected counts and `m`/`u` updates. Splink does exactly this on a sample of pairs, with the prior estimated separately by `estimate_probability_two_random_records_match`. With labelled pairs, both can be estimated directly.

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="Fellegi-Sunter field weights: name agree plus 4.2, disagree minus 3.1, zip agree plus 2.6, disagree minus 2.8. The summed weight falls into one of three bands: below the low threshold no match, between the thresholds review, above the high threshold match.">
<text class="h" x="230" y="20" text-anchor="middle">Fellegi-Sunter: weights add, thresholds decide</text>
<text class="s m" x="30" y="52">field</text>
<text class="s m" x="250" y="52" text-anchor="middle">agree</text>
<text class="s m" x="370" y="52" text-anchor="middle">disagree</text>
<text x="30" y="80">name</text>
<text class="mono" x="250" y="80" text-anchor="middle">+4.2</text>
<text class="mono" x="370" y="80" text-anchor="middle">−3.1</text>
<text x="30" y="106">zip</text>
<text class="mono" x="250" y="106" text-anchor="middle">+2.6</text>
<text class="mono" x="370" y="106" text-anchor="middle">−2.8</text>
<path class="gr" d="M20,118 H440"/>
<text class="s m" x="30" y="138">name + zip agree: 4.2 + 2.6 = 6.8</text>
<text class="s m" x="30" y="156">name agrees, zip differs: 4.2 − 3.1 = 1.2</text>
<text class="s wa" x="230" y="176" text-anchor="middle">λ</text>
<text class="s wa" x="330" y="176" text-anchor="middle">μ</text>
<rect class="bxw" x="30" y="186" width="200" height="32"/>
<rect class="bx" x="230" y="186" width="100" height="32"/>
<rect class="bxo" x="330" y="186" width="100" height="32"/>
<text class="s" x="130" y="206" text-anchor="middle">no match</text>
<text class="s" x="280" y="206" text-anchor="middle">review</text>
<text class="s" x="380" y="206" text-anchor="middle">match</text>
<path class="ln" d="M30,218 H430"/>
<path class="ln" d="M30,214 V222"/>
<path class="ln" d="M180,214 V222"/>
<path class="ln" d="M330,214 V222"/>
<path class="ln" d="M430,214 V222"/>
<text class="s m" x="30" y="236" text-anchor="middle">−6</text>
<text class="s m" x="180" y="236" text-anchor="middle">0</text>
<text class="s m" x="330" y="236" text-anchor="middle">6</text>
<text class="s m" x="430" y="236" text-anchor="middle">10</text>
<path class="lw dash" d="M230,180 V218"/>
<path class="lw dash" d="M330,180 V218"/>
<circle class="fm" cx="210" cy="218" r="6"/>
<circle class="fo" cx="350" cy="218" r="6"/>
<text class="s m" x="210" y="254" text-anchor="middle">W = 1.2</text>
<text class="s m" x="350" y="254" text-anchor="middle">W = 6.8</text>
<text class="s m" x="230" y="280" text-anchor="middle">λ = review starts · μ = auto-match</text>
<text class="s m" x="230" y="302" text-anchor="middle">thresholds come from error costs, not from P = 0.5</text>
</svg>
<figcaption>A pair's weight is a sum of per-field evidence: agreeing on a rare value adds a lot, disagreeing subtracts. The two thresholds split the axis into no-match, review and match.</figcaption>
</figure>

**Known weaknesses.** Conditional independence is often false: name and email, or surname and address, are correlated, so the model double-counts evidence. Practice: merge correlated fields into one comparison, add interaction terms, or move to a learned classifier. The second weakness is that `u` estimated from random pairs is dominated by obviously different records; a sampled set closer to the block population is better.

## 2. Blocking strategies

Blocking maps each record to one or more keys and compares only pairs sharing a key. Quality has two axes:

- **Reduction ratio** `RR = 1 - |C| / |A × B|`: how many pairs were removed.
- **Pair completeness** (pairs quality) `PQ = |C ∩ M| / |M|`: of the true matches, how many survived.

You want high `PQ` at high `RR`. The trade-off curve is the whole story; a blocker that keeps every pair is useless, and one that drops true matches caps the recall of everything downstream.

**Classic families:**

- **Standard blocking**: exact key (surname, zip, first 3 chars). Simple, brittle to typos.
- **Compound / multiple keys**: union several rules (`email`, `phone`, `(soundex(last), zip3)`). More rules raise recall and cost.
- **Sorted neighborhood**: sort by key, slide a window of size `w`; `n·w` comparisons, good for near-identical keys.
- **Phonetic keys**: Soundex, Metaphone, NYSIIS for names.
- **N-gram / MinHash LSH**: shingles → MinHash signature → band into buckets. With `b` bands of `r` rows, a pair with Jaccard `J` lands together with probability `1 - (1 - J^r)^b`.
- **Canopy clustering**: cheap coarse similarity creates overlapping canopies; expensive comparisons stay inside.

**Skew is the practical killer.** One block for a common surname can hold hundreds of thousands of records and dominate the cost. Cap block size, or split big blocks by a secondary key.

**Learned blocking.** DeepER (2017) learned attribute embeddings with RNNs and used them both for blocking (LSH over embeddings) and matching. SC-Block learns blocking keys with supervised contrastive learning. UniBlocker learns blocking without heavy supervision. BlockingPy packages approximate-nearest-neighbor blocking for Python. Dedupe learns blocking predicates from labelled pairs: it searches small sets of predicates that cover the known duplicates without exploding the candidate count.

**Meta-blocking.** Build the block graph (nodes = records, edge weight = number of blocks co-occurring), then prune low-weight edges. Supervised meta-blocking learns which edges are promising. It is a post-processing step on top of any blocker.

**Train and predict blocking are different.** For model training you want a sample that looks like the whole pair population (random-ish blocking); for prediction you want aggressive pruning. Splink keeps separate rule sets for the two phases.

## 3. String similarity methods

Field comparators turn two strings into a number or a level.

- **Levenshtein (edit distance)**: DP over prefixes, cost 1 per insert/delete/substitute, `O(nm)`. Normalized: `1 - d / max(len)`. Implementations: `rapidfuzz`, `jellyfish`, `python-Levenshtein`.
- **Jaro-Winkler**: Jaro matches characters within a window `floor(max/2) - 1`, counts transpositions, and averages three ratios; Winkler boosts pairs with a common prefix (up to 4 chars, factor 0.1). Strong on short names, weaker on long free text.
- **Token-based**: Jaccard or cosine over token sets, q-gram Jaccard, TF-IDF cosine, Monge-Elkan. Good for addresses and long fields where word order moves.
- **Phonetic**: Soundex (letter + 3 digits), Metaphone, NYSIIS. Handle "Smith"/"Smyth".
- **Sequence matcher**: Ratcliff-Obershelp (`difflib.SequenceMatcher`).

**Learned embeddings.** Instead of hand-tuned string metrics, learn a vector per record (or per field value) and compare with cosine or dot product.

- DeepER embeds attribute values with RNNs and feeds the pair to a classifier; the same embeddings support LSH blocking.
- Magellan / DeepMatcher moved from handcrafted features to hybrid and then deep models.
- Ditto casts entity matching as sequence-pair classification: serialize two records, fine-tune BERT, classify match / non-match. It is the reference point for "PLM-based matching".
- General sentence embeddings (Sentence-BERT and friends) give a cheap learned comparator without task labels.

The trade-off: string metrics are zero-shot, interpretable and fast; embeddings need labels or a pre-trained domain, and they are less explainable. A common design uses embeddings for blocking and Fellegi-Sunter style levels for the final decision, because the levels stay auditable.

**Use levels, not raw scores.** A comparator that returns `exact / strong / weak / mismatch` (each with its own `m` and `u`) plugs straight into Fellegi-Sunter and is easier to tune than a raw float threshold.

## 4. Active learning

Labels are the scarce resource. In a customer table, matching pairs might be 1 in 10^5, so random labelling spends almost all its budget on easy negatives. Active learning picks the pairs where a label changes the model most.

**The loop:** train on current labels → score the unlabelled pool → select `k` pairs → label → retrain. Dedupe implements exactly this: it samples pairs from the blocked index, asks "do these records refer to the same thing?" with yes / no / unsure, and refits after each round.

**Selection strategies:**

- **Uncertainty sampling**: pairs whose probability is near the decision boundary (or inside the review band). The default, cheap and effective.
- **Query by committee / diversity**: several models disagree, or spread the queries across blocks and field patterns.
- **Contrastive / expected-error**: pick the pair whose label most reduces expected loss.
- **Propagation**: once a pair is labelled, its cluster constrains its neighbours, so one label covers many pairs.

**Troubleshooting:**

- Class imbalance: sample a mixed pool (some blocked pairs, some random) rather than uniform pairs.
- Selection bias: actively chosen labels are not a random sample, so tune and report on a separate held-out random sample.
- Noisy labels: "unsure" must be an option; reviewers disagree on borderline pairs.
- Stopping: label budget, stable `m`/`u` estimates, or a plateau in F1 on the held-out sample.

Benchmarks: the active-learning-for-entity-matching benchmark (2003.13114), ALMatcher (pool-based AL for EM, 2211.00311) and Battleship (an AL selection strategy for EM, 2311.15685).

## 5. Thresholds and clerical review

**Two thresholds, three actions.** The Fellegi-Sunter band structure is the standard operating model:

| Region | Action | Requirement |
|---|---|---|
| `W > μ` | auto-match | very high precision |
| `λ ≤ W ≤ μ` | clerical review | human decides |
| `W < λ` | auto non-match | very high recall |

**Choosing them.** Two routes:

1. **Cost-based**: minimize `C_fp · (1-p) · FPR + C_fn · p · FNR` over the thresholds. A false merge in billing and a missed duplicate usually have very different costs.
2. **Target-based**: fix auto-match precision (say 99%) and maximize recall; Splink's threshold selection tool plots precision/recall against the threshold on labelled pairs, dedupe maximizes F1 by default or trades recall with a weight.

**Clerical review.** The review band is a work queue: sort by uncertainty, cap daily volume, show the field-by-field comparison, and record decisions as new training labels. Feed them back into the model. Review is also where you discover that a comparator is broken.

**Evaluation is two-level.**

- **Pair level**: precision / recall / F1 over pairs. Easy with labels, but blind to cluster errors.
- **Cluster level**: B³ (Bagga-Baldwin: precision and recall per cluster, averaged over records), pairwise cluster metric, or cluster F1 (best matching between predicted and true clusters).

A deduper can have perfect pair precision and still produce a wrong entity when one bad edge chains two clusters. Splink's edge metrics and cluster metrics exist precisely because of this gap. Ground truth is expensive, so evaluation uses a labelled sample with weights; the ER evaluation literature (1509.04238) makes the case for reporting both levels and being explicit about the sampling.

**Calibration check.** The model probability should mean what it says: among pairs scored `P = 0.9`, about 90% should be matches. If not, the weights or the prior are off, and any cost-based threshold is meaningless.

## 6. Customer deduper implementation

A concrete recipe for a customer table (`name, email, phone, address, zip, dob`).

**1. Profile and normalize.**
- email: lowercase, trim, drop nothing silently (plus-tags are meaningful to some systems).
- phone: digits only → E.164; a shared switchboard number is a weak signal, flag it.
- name: casefold, strip punctuation, keep tokens; "Bob" and "Robert" need a nickname table if you care.
- address: parse into street / city / zip, expand `Ave → Avenue`.
- Keep the raw values for the golden record.

**2. Choose fields and comparators.** email exact, phone exact, name Jaro-Winkler, address token Jaccard, zip exact. Add a "missing" level per field: missing is not disagreement.

**3. Block.** Union of: exact email, exact phone, `(soundex(last), zip3)`, `(first initial, last, zip)`. Measure the rule set: comparisons generated, pair completeness on a labelled sample, biggest block size.

**4. Score.** Fellegi-Sunter (Splink on DuckDB for millions of rows) or a learned classifier (dedupe's logistic regression over comparison features).

**5. Cluster.** Pair scores become a graph. *Connected components* is simple but chains. *Centroid linkage* (dedupe) repeatedly merges the pair with the highest similarity to the current cluster centroid and requires the centroid check to pass, which resists chaining. *Correlation clustering* optimizes a global objective but is expensive.

<figure class="dg">
<svg viewBox="0 0 440 340" role="img" aria-label="Top panel: pair edges A-B, B-C and D-E become two entities by connected components. Bottom panel: A-B scores 0.9 and B-C 0.9 but A-C only 0.3, so connected components merges all three while centroid linkage can split C off.">
<text class="h" x="220" y="20" text-anchor="middle">From pairs to entities</text>
<ellipse class="bx" cx="140" cy="80" rx="95" ry="42"/>
<ellipse class="bx" cx="330" cy="80" rx="52" ry="38"/>
<circle class="fa" cx="65" cy="85" r="8"/>
<circle class="fa" cx="140" cy="62" r="8"/>
<circle class="fa" cx="215" cy="88" r="8"/>
<circle class="fa" cx="310" cy="75" r="8"/>
<circle class="fa" cx="350" cy="95" r="8"/>
<path class="lo" d="M73,82 L132,66"/>
<path class="lo" d="M148,66 L207,85"/>
<path class="lo" d="M318,78 L342,90"/>
<text class="s m" x="140" y="138" text-anchor="middle">entity 1</text>
<text class="s m" x="330" y="132" text-anchor="middle">entity 2</text>
<path class="gr" d="M20,165 H420"/>
<text class="h" x="220" y="190" text-anchor="middle">Chaining: strong pairs, weak third</text>
<circle class="fa" cx="80" cy="245" r="8"/>
<circle class="fa" cx="200" cy="225" r="8"/>
<circle class="fa" cx="320" cy="250" r="8"/>
<path class="lo" d="M88,242 L192,228"/>
<path class="lo" d="M208,228 L312,247"/>
<path class="lw dash" d="M86,249 L314,251"/>
<text class="s ok" x="140" y="222" text-anchor="middle">0.9</text>
<text class="s ok" x="260" y="224" text-anchor="middle">0.9</text>
<text class="s wa" x="200" y="272" text-anchor="middle">0.3</text>
<text class="s m" x="220" y="302" text-anchor="middle">connected components merges all three;</text>
<text class="s m" x="220" y="322" text-anchor="middle">centroid linkage can split C off</text>
</svg>
<figcaption>Clustering is not matching: transitive closure merges a whole chain from pairwise edges, so one weak edge can fuse two entities.</figcaption>
</figure>

**6. Review and persist.** Manual review queue for the grey band; stable entity IDs; merge / unmerge audit log; golden record by survivorship (most recent, most complete per field).

**7. Go incremental.** New records match against the current entity index first, then re-cluster locally. Re-clustering everything on every insert does not scale.

**Tooling summary:**

| Tool | Strength | Weakness |
|---|---|---|
| `dedupe` | active learning, learned blocking, clustering | Python-only, single machine |
| `Splink` | Fellegi-Sunter at scale, DuckDB/Spark/Athena | needs labels or careful EM assumptions |
| `recordlinkage` | classic algorithms, index classes | small scale |
| `rapidfuzz` | fast string comparators | comparator only |

## The single fact

**Entity resolution is two separate problems: a cheap candidate generator (blocking) that decides which pairs to compare, and a scored matcher over those pairs whose output must then be clustered into entities; each stage has its own recall failure, so each stage needs its own metric.**

## What is still missing

- A hands-on run on a real customer table with ground truth, comparing Splink vs dedupe on the same data.
- Cluster-level evaluation code (B³, cluster F1) in a small notebook.
- Incremental ER: how to update clusters without full recomputation.
- LLM-based matching and blocking (how well does a prompt-based matcher do on hard pairs?), and its cost.
- Privacy / governance: entity deletion and merge-unmerge audit in a production deduper.

## Next targets

- Item 437: Knowledge graphs (see `content/todos.md`).

## Sources

**Fellegi-Sunter**
- Fellegi & Sunter, "A Theory for Record Linkage", JASA 64(328), 1969.
- Splink docs, "The Fellegi-Sunter model": https://moj-analytical-services.github.io/splink/topic_guides/theory/fellegi_sunter.html
- Splink docs, "Training rationale" (EM for m/u, prior estimation): https://moj-analytical-services.github.io/splink/topic_guides/training/training_rationale.html
- Splink docs, "Term frequency adjustments": https://moj-analytical-services.github.io/splink/topic_guides/comparisons/term-frequency.html
- Wikipedia, "Record linkage": https://en.wikipedia.org/wiki/Record_linkage

**Blocking**
- Papadakis et al., blocking survey, arXiv:1905.06167.
- End-to-end ER survey, arXiv:1905.06397.
- Splink docs, "Blocking rules" and "Blocking analysis": https://moj-analytical-services.github.io/splink/topic_guides/blocking/blocking_rules.html
- Dedupe docs, "Making smart comparisons": https://docs.dedupe.io/en/latest/how-it-works/Making-smart-comparisons.html
- DeepER, arXiv:1710.00597.
- SC-Block, arXiv:2303.03132.
- UniBlocker, arXiv:2404.14831.
- BlockingPy, arXiv:2504.04266.
- Supervised meta-blocking, arXiv:2204.08801.

**String similarity**
- Wikipedia, "Jaro-Winkler distance": https://en.wikipedia.org/wiki/Jaro%E2%80%93Winkler_distance
- Wikipedia, "Levenshtein distance": https://en.wikipedia.org/wiki/Levenshtein_distance
- Wikipedia, "MinHash" and "Locality-sensitive hashing".
- Splink docs, "String comparators": https://moj-analytical-services.github.io/splink/topic_guides/comparisons/comparators.html
- Ditto, arXiv:2004.00584.

**Active learning**
- Dedupe docs, "How it works": https://docs.dedupe.io/en/latest/how-it-works/How-it-works.html
- AL benchmark for EM, arXiv:2003.13114.
- ALMatcher, arXiv:2211.00311.
- Battleship AL strategy, arXiv:2311.15685.

**Thresholds and review**
- Splink docs, "Clerical labelling": https://moj-analytical-services.github.io/splink/topic_guides/evaluation/labelling.html
- Splink docs, "Edge metrics": https://moj-analytical-services.github.io/splink/topic_guides/evaluation/edge_metrics.html
- Dedupe docs, "Choosing a good threshold": https://docs.dedupe.io/en/latest/how-it-works/Choosing-a-good-threshold.html
- ER evaluation, arXiv:1509.04238.

**Clustering and collective ER**
- Dedupe docs, "Grouping duplicates": https://docs.dedupe.io/en/latest/how-it-works/Grouping-duplicates.html
- Splink docs, "Linked data as graphs": https://moj-analytical-services.github.io/splink/topic_guides/theory/linked_data_as_graphs.html
- ASPEN collective ER, arXiv:2408.06961.
