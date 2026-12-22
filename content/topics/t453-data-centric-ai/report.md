# 453 — Data-centric AI

**Part:** 12 MLOps > Data Foundations > Data-centric AI
**Status:** done
**Started:** 2026-12-22
**Method:** arXiv / ACM / Semantic Scholar literature search → read primary papers and surveys → notes

## What it is: the model stays, the data moves

Most ML practice is **model-centric**: the dataset is a fixed input, and the engineer iterates on the architecture, loss, optimizer and hyperparameters until the metric moves. **Data-centric AI** flips the knob: hold the model family (and often a fixed baseline) while you systematically improve the data — labels, coverage, duplicates, outliers, ordering, documentation.

Andrew Ng's framing is the common definition: data-centric AI is *the discipline of systematically engineering the data used to build an AI system* (Ng, 2021; the same framing motivates the DataPerf benchmark suite, arXiv:2207.10062). The comprehensive survey by Zha et al. organizes the field into three missions: **training data development** (collection, labeling, augmentation, cleaning), **inference data development** (the inputs the deployed model meets), and **data maintenance** (quality monitoring, versioning, privacy) (arXiv:2303.10158). Jarrahi et al. derive six guiding principles for the practice, including treating data quality and dynamism as first-class concerns rather than a one-off preprocessing step (arXiv:2211.14611, CACM 2023).

The strongest empirical argument is not a leaderboard but a field study: in "Data Cascades in High-Stakes AI", 92% of 53 interviewed practitioners across India, East/West Africa and the US had experienced at least one **data cascade** — compounding downstream failures triggered by upstream data problems — and 45.3% had experienced two or more. Cascades were opaque, delayed (up to 2–3 years), and often avoidable with early data work; the paper's title quotes a practitioner: *"Everyone wants to do the model work, not the data work"* (Sambasivan et al., CHI 2021, https://dl.acm.org/doi/fullHtml/10.1145/3411764.3445518).

It is not a rejection of modeling. A later position paper argues that academic data-quality standards often do not survive industrial constraints and proposes "model-based data-centric AI" that keeps model considerations inside the data loop (arXiv:2403.01832). The honest claim is: **when the model is already strong and the domain is messy, data is usually the higher-leverage knob; when the data is clean and the architecture is the bottleneck, model work wins.** Choose deliberately instead of by habit.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two loops side by side. Model-centric: data is frozen, the engineer changes model and code after error analysis. Data-centric: the model is frozen, the engineer changes dataset and labels after error analysis.">
<defs><marker id="t453r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t453r1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">Model-centric</text>
<text class="h" x="360" y="22" text-anchor="middle">Data-centric</text>
<line class="gr" x1="240" y1="8" x2="240" y2="242"/>
<rect class="bxa" x="40" y="38" width="160" height="34" rx="5"/>
<text class="s" x="120" y="59" text-anchor="middle">data (frozen)</text>
<rect class="bx" x="40" y="94" width="160" height="34" rx="5"/>
<text class="s" x="120" y="115" text-anchor="middle">model + code</text>
<rect class="bx" x="40" y="150" width="160" height="34" rx="5"/>
<text class="s" x="120" y="171" text-anchor="middle">error analysis</text>
<path class="ln" d="M120,72 V92" marker-end="url(#t453r1a)"/>
<path class="ln" d="M120,128 V148" marker-end="url(#t453r1a)"/>
<path class="la" d="M40,167 H18 V55 H38" marker-end="url(#t453r1b)"/>
<text class="s ac" x="14" y="215">change the model</text>
<rect class="bx" x="280" y="38" width="160" height="34" rx="5"/>
<text class="s" x="360" y="59" text-anchor="middle">model (frozen)</text>
<rect class="bxa" x="280" y="94" width="160" height="34" rx="5"/>
<text class="s" x="360" y="115" text-anchor="middle">dataset + labels</text>
<rect class="bx" x="280" y="150" width="160" height="34" rx="5"/>
<text class="s" x="360" y="171" text-anchor="middle">error analysis</text>
<path class="ln" d="M360,72 V92" marker-end="url(#t453r1a)"/>
<path class="ln" d="M360,128 V148" marker-end="url(#t453r1a)"/>
<path class="la" d="M440,167 H462 V55 H442" marker-end="url(#t453r1b)"/>
<text class="s ac" x="466" y="215" text-anchor="end">change the data</text>
<text class="s m" x="240" y="238" text-anchor="middle">same goal (lower error), different knob</text>
</svg>
<figcaption>Both loops are error-driven; they differ in which part is held fixed while the other is edited.</figcaption>
</figure>

## Dataset as engineering artifact

Once data is the thing you iterate on, it needs the same engineering treatment as code: a spec, tests, versions, owners and documentation.

**Documentation.** *Datasheets for Datasets* proposes that every dataset ship with a datasheet covering motivation, composition, collection process, preprocessing/cleaning/labeling, uses, distribution, maintenance and legal/ethical considerations (Gebru et al., arXiv:1803.09010, CACM 2021). Data Cards adapt the idea to industry practice with structured, stakeholder-oriented summaries (Pushkarna et al., arXiv:2204.01075), and machine-readable formats such as Croissant-RAI let tooling read the metadata instead of a human (arXiv:2407.16883). A large-scale audit of 7,433 Hugging Face dataset cards found completion rates uneven and the "Considerations for Using the Data" section the least filled (arXiv:2401.13822) — documentation exists, but it is often thin exactly where misuse risk lives.

**Versioning and lineage.** Data must be pinnable: DVC for content-addressed data and pipeline stages, lakeFS for git-style branches over object storage, Delta/Iceberg time travel for table snapshots (see `content/book/ch15/02-data-infrastructure.md` in this repo; Delta Lake's `timestampAsOf` is the canonical "what did the features look like before the bad deploy?" query).

**Tests.** Treat a dataset like software with assertions: row counts, schema and dtypes, null rates, label distribution, per-slice coverage, duplicate rate, PII checks, and a frozen "golden" evaluation set. Data-quality tooling surveys list the same dimensions across tools but note that generally applicable metrics are still rarely implemented (arXiv:1907.08138; arXiv:2406.19614).

**Benchmarks for the artifact itself.** DataComp makes the dataset the experimental subject: a 12.8B image-text candidate pool, standardized CLIP training code, and 38 downstream test sets across four compute scales. Its best baseline, DataComp-1B, reached 79.2% zero-shot ImageNet with CLIP ViT-L/14, 3.7 points above OpenAI's CLIP ViT-L/14 trained with the same procedure and compute (arXiv:2304.14108). DataPerf does the same for data-centric algorithms with five initial benchmarks spanning vision, speech, acquisition, debugging and diffusion prompting (arXiv:2207.10062). The lesson: **if you change data, you need a fixed model, fixed compute and a held-out evaluation, or you cannot attribute the gain.**

## Labeling errors

Labels are the most expensive and least reliable part of most supervised datasets. Error sources: annotator mistakes, ambiguous guidelines, genuinely subjective tasks, stale labels after a taxonomy change, and weak supervision.

**Confident learning** estimates label errors without a clean reference set. It uses out-of-sample predicted probabilities to (1) prune examples that are confidently wrong, (2) count the estimated joint distribution of given (noisy) labels and latent true labels using per-class thresholds, and (3) rank examples by confidence so the worst suspects are audited first. Under a class-conditional noise assumption the estimator is provably consistent, and it is model- and modality-agnostic (Northcutt, Jiang & Chuang, JAIR 2021, arXiv:1911.00068). Notably it found label errors in MNIST, a dataset long treated as error-free.

How bad is it in practice? *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks* audited 10 commonly used vision, NLP and audio test sets and estimated **at least 3.3% average label errors**, with **at least 6% in the ImageNet validation set**; crowdsourced human validation confirmed **51%** of the algorithmically flagged candidates. The consequences are not cosmetic: corrected test sets can change which model wins. The authors show ResNet-18 can outperform ResNet-50 on ImageNet if the prevalence of originally mislabeled test examples rises by just 6%, and VGG-11 can beat VGG-19 on CIFAR-10 with a 5% rise (Northcutt, Athalye & Mueller, NeurIPS 2021 Datasets & Benchmarks, arXiv:2103.14749).

**What to do about noisy labels.** A survey of 62 robust-training methods groups them into five families: robust losses, sample weighting, sample selection, meta-learning, and combinations (Song et al., TNNLS 2022, arXiv:2007.08199). A second survey reviews noise models and noise-model-free methods for vision classification (arXiv:1912.05170), and a third covers the broader label-noise representation learning taxonomy (arXiv:2011.04406).

Practical order I would use: audit a stratified sample first (not the whole set), have multiple annotators on the ambiguous strata, measure agreement, write the disagreement examples back into the guideline, use golden questions to catch drift, and only then automate detection. Clean the **test set** before trusting any model ranking. The temptation to "fix" the eval set until your model wins is exactly the failure the label-errors paper warns about.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A three by three label audit matrix. Rows are given labels, columns are model predictions. The diagonal cells are likely correct; an off-diagonal cell with a high count, 14 cats predicted as dogs, is flagged for human review. The bottom ranks all examples by predicted margin so reviewers start with the lowest margin.">
<defs><marker id="t453r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Label audit: given vs predicted</text>
<text class="s m" x="88" y="52" text-anchor="middle">cat</text>
<text class="s m" x="158" y="52" text-anchor="middle">dog</text>
<text class="s m" x="228" y="52" text-anchor="middle">bird</text>
<text class="s m" x="290" y="52" text-anchor="middle">predicted →</text>
<text class="s m" x="58" y="80" text-anchor="end">cat</text>
<rect class="bxo" x="60" y="62" width="56" height="26"/>
<text class="s mono" x="88" y="80" text-anchor="middle">40</text>
<rect class="bxw" x="130" y="62" width="56" height="26"/>
<text class="s mono wa" x="158" y="80" text-anchor="middle">14</text>
<rect class="bx" x="200" y="62" width="56" height="26"/>
<text class="s mono" x="228" y="80" text-anchor="middle">1</text>
<text class="s m" x="58" y="114" text-anchor="end">dog</text>
<rect class="bx" x="60" y="96" width="56" height="26"/>
<text class="s mono" x="88" y="114" text-anchor="middle">5</text>
<rect class="bxo" x="130" y="96" width="56" height="26"/>
<text class="s mono" x="158" y="114" text-anchor="middle">35</text>
<rect class="bx" x="200" y="96" width="56" height="26"/>
<text class="s mono" x="228" y="114" text-anchor="middle">0</text>
<text class="s m" x="58" y="148" text-anchor="end">bird</text>
<rect class="bx" x="60" y="130" width="56" height="26"/>
<text class="s mono" x="88" y="148" text-anchor="middle">2</text>
<rect class="bx" x="130" y="130" width="56" height="26"/>
<text class="s mono" x="158" y="148" text-anchor="middle">1</text>
<rect class="bxo" x="200" y="130" width="56" height="26"/>
<text class="s mono" x="228" y="148" text-anchor="middle">25</text>
<text class="s wa" x="302" y="80">14 cats look like dogs</text>
<text class="s m" x="302" y="98">→ review these first</text>
<text class="s m" x="20" y="182">Rank every example by margin</text>
<text class="s mono m" x="20" y="200">margin = p(correct) − p(best other)</text>
<rect class="bx" x="20" y="210" width="130" height="18" rx="3"/>
<text class="s" x="85" y="223" text-anchor="middle">low margin → audit</text>
<rect class="bx" x="160" y="210" width="130" height="18" rx="3"/>
<text class="s m" x="225" y="223" text-anchor="middle">high margin → keep</text>
<path class="ln" d="M150,219 H158" marker-end="url(#t453r2a)"/>
</svg>
<figcaption>Off-diagonal mass is the suspect pool; a margin ranking turns millions of rows into a short human review queue.</figcaption>
</figure>

## Outlier triage

Outlier detection produces a score; **triage** produces a decision. The distinction matters because blindly deleting outliers is one of the most common data-centric mistakes.

Detection itself is a large field. An AI-assurance survey groups methods into statistical, distance-based, density-based, clustering-based, learning-based and ensemble families, and notes that "outlier" is domain- and application-dependent (arXiv:2112.00588). A generalized OOD survey unifies outlier detection with anomaly detection, novelty detection, open-set recognition and out-of-distribution detection (arXiv:2407.21794), and a meta-survey of 25 general surveys finds consensus on the difficulty of high-dimensional data and benchmarking but not on local-vs-global outlier taxonomies (arXiv:2312.07101).

A workable triage policy, bucket by bucket:

1. **Impossible or corrupt** (negative age, image truncated, timestamp in the future) → drop or repair at the source.
2. **Valid but mislabeled** (a cat labeled dog) → relabel; this is a label-error case, not an outlier case.
3. **Rare but real** (fraud, disease, a new class, a sensor failure you actually care about) → keep; maybe upweight, add a slice metric, or route to a human.
4. **Adversarial or poisoned** → remove and audit the collection path.
5. **Unexplained** → inspect a small sample manually; never auto-delete the tail just because it is unusual.

Why so cautious? Outliers are often the most informative examples (fraud, failures, new physics), and automated "hard example" pruning becomes outlier-dominated when labels are noisy (arXiv:2302.06960; the coreset survey makes the same point for hardest-first selection, arXiv:2505.17799). Human reviewers are also biased: an ICDE-style study finds representativeness heuristics that flag atypical-but-valid data and omission bias that prefers leaving values missing over imputing them (arXiv:2602.19368).

Operationally: rank by score, group by slice or cluster, cap the review queue, record every decision (keep / fix / drop / relabel) with a reason, and feed corrected labels back into the label store. The triage log is itself a dataset artifact.

## Near-duplicate detection

Duplicates waste compute, inflate the effective weight of some examples, leak test data into training, and make memorization worse. There are three levels, with different tools:

- **Exact duplicates** — byte-identical files or records. Hash them. For images hash the decoded pixels, not the file bytes, because metadata changes the bytes but not the image.
- **Near duplicates (lexical)** — the same text with small edits, boilerplate, counters or timestamps. Shingle the document into n-grams, measure Jaccard similarity, and use **MinHash + LSH** (Broder, 1997) or **SimHash** (Charikar, 2002) to avoid comparing every pair. This is the method in Lee et al.'s deduplication work.
- **Semantic duplicates** — different words or pixels, same meaning. Embed each item with a pretrained encoder, cluster the embeddings (k-means), and remove items above a cosine-similarity threshold within each cluster. **SemDeDup** does exactly this and removed 50% of a LAION subset with minimal performance loss, effectively halving training time (Abbas et al., arXiv:2303.09540).

The evidence that this is not just housekeeping is strong. Lee et al. found that existing language-model datasets contain many near-duplicate examples and long repeated substrings; over **1% of unprompted LM output** was copied verbatim from training data, and C4 contained a single 61-word English sentence repeated **over 60,000 times**. Deduplicating let models emit memorized text **ten times less often** and need fewer training steps for the same or better accuracy; it also reduced train-test overlap, which affected **over 4% of the validation sets** of standard datasets (Lee et al., ACL 2022, arXiv:2107.06499). Duplicates also concentrate privacy risk: a sequence present 10 times in training is generated on average ~1000 times more often than a sequence present once, and deduplication substantially reduces membership-inference-style attacks (Kandpal, Wallace & Raffel, ICML 2022, arXiv:2202.06539).

Design choices to log: the granularity (sentence, paragraph, document, image), the similarity definition and threshold, which copy you keep (highest quality, earliest, canonical source), and what you do across splits (deduplicate train against test and validation, always). Semantic dedup can remove legitimate diversity, so check downstream metrics rather than assuming fewer is better.

## Dataset improvement

Dataset improvement is the outer loop that uses everything above: find what is broken, fix it, re-measure. A repeatable version:

1. **Freeze the model and the metric.** Use a clean held-out set (label errors fixed) and slice-level metrics, not one aggregate.
2. **Do error analysis.** Sample errors, cluster them, write an error taxonomy.
3. **Rank interventions by expected gain per unit of cost.** A wrong label in a frequent class usually beats a rare-class edge case; a missing slice can beat both.
4. **Change one data thing.** Relabel a stratum, remove a duplicate cluster, add hard negatives, rebalance a slice, reorder the curriculum.
5. **Version and retrain.** Keep the data diff alongside the code diff.
6. **Compare against a random/data-unchanged baseline at equal compute.** Then keep, revert, or iterate.

The research landscape supports each step. Data selection surveys taxonomize quality filters, deduplication, heuristic rules, classifier-based filtering, importance resampling (e.g., DSIR) and diversity sampling (arXiv:2402.16827). Active learning adds the budget question: *which unlabeled examples are worth labeling next?* Deep active learning surveys group query strategies by uncertainty, diversity and representation (arXiv:2405.00334). Dataset refinement surveys organize the same space into data sampling, subset selection and active learning (arXiv:2210.11717). DataComp shows the whole loop works at scale when evaluation is standardized (arXiv:2304.14108).

Two guardrails. **Fix upstream, not downstream**: data cascades are usually triggered at collection or labeling time and only become visible at deployment (Sambasivan et al., CHI 2021). **Do not tune the test set**: improvements must be measured on data you did not use to choose the fix.

## Coreset selection

A **coreset** is a small subset that preserves the learning signal of the full set: choose `S ⊂ T` with `|S| ≪ |T|` so that a model trained on `S` generalizes about as well as one trained on `T` (formal statement in arXiv:2505.17799). It is the "remove" counterpart of dataset improvement's "add/fix", and it underlies efficient training, active learning, continual learning and NAS.

The 2025 survey's taxonomy is a good map (arXiv:2505.17799):

- **Training-free** — random, k-center greedy, herding. Cheap, embedding-dependent.
- **Training-oriented** — score-based (forgetting events, GraNd/EL2N, loss), decision-boundary (DeepFool, CAL), submodular (facility location, PRISM), gradient matching (CRAIG, GradMatch), bilevel optimization (GLISTER, RETRIEVE).
- **Label-free** — pseudo-label or self-supervised variants such as ELFS and ZCore.

What actually holds up:

- **Random is a strong baseline.** DeepCore's empirical study on CIFAR-10 and ImageNet found that although methods have advantages in some settings, random selection remains competitive (arXiv:2204.08499).
- **Pruning can beat power-law scaling.** Sorscher et al. show theoretically that a good pruning metric can move error from power-law toward exponential scaling in pruned dataset size, and empirically observe better-than-power-law scaling on CIFAR-10, SVHN and ImageNet. Most existing metrics did not scale to ImageNet; a cheap self-supervised metric performed comparably to the best supervised ones (NeurIPS 2022 Outstanding Paper, arXiv:2206.14486).
- **Coverage matters at high pruning rates.** Importance-only methods collapse at 90% pruning, sometimes below random, because they over-select a narrow region. Coverage-centric selection jointly considers coverage and importance and, at 90% pruning on CIFAR-10, beats prior SOTA by at least 19.56 points and random by 7.04 points (ICLR 2023, arXiv:2210.15809).

Recipe: establish random at the budget; try an embedding-coverage method; add a difficulty score only if it helps a clean validation set; and never evaluate the coreset with the same model that scored it.

## Curriculum learning

**Curriculum learning** orders training examples from easy to hard, mimicking a human syllabus. The standard framework is **Difficulty Measurer + Training Scheduler**: something scores difficulty, something decides when to admit harder examples (Wang, Chen & Zhu, TPAMI 2021, arXiv:2010.13166). The idea traces to Bengio et al., *Curriculum Learning* (ICML 2009, DOI 10.1145/1553374.1553380), who argued it acts like a continuation method: start where the objective is smoother and gradually move to the harder objective. **Self-paced learning** (Kumar et al., NeurIPS 2010) makes the curriculum model-driven: the learner selects easy examples with a regularizer and expands its selection as it improves. The survey groups automatic curricula into self-paced, transfer-teacher and RL-teacher families (arXiv:2010.13166).

Evidence is real but conditional. The TPAMI survey documents gains in convergence and generalization across vision and NLP. For LLM pretraining, a 2025 systematic study trained over 200 models on up to 100B tokens and found curriculum ordering consistently accelerated early and mid-training, cutting **18–45% of training steps** to reach baseline performance; used as a warmup before standard random sampling it gave sustained gains up to **3.5%**. Compression ratio, lexical diversity and readability were the most useful difficulty signals (arXiv:2506.11300). Related RL work keeps the same shape of idea: sample problems of intermediate difficulty for the current policy (e.g., adaptive curriculum RL fine-tuning, arXiv:2504.05520).

Cautions: "easy" is model-dependent, so a curriculum tuned on a small proxy may not transfer; anti-curriculum (hard first) sometimes wins; and if difficulty correlates with demographic or domain attributes, a curriculum can amplify bias. Treat ordering as one more data hyperparameter and evaluate it on the clean held-out set.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A curriculum schedule. The x axis is training progress, the y axis is the difficulty admitted. Three pacing curves: step admits easy data then jumps, linear rises steadily, logarithmic rises fast early then flattens. A shaded band shows the zone where examples are useful: not too easy, not too hard.">
<text class="h" x="20" y="22">Pacing: which examples enter, when</text>
<path class="ln" d="M70,210 H380"/>
<path class="ln" d="M70,210 V60"/>
<text class="s m" x="225" y="234" text-anchor="middle">training progress →</text>
<text class="s m" x="32" y="135" text-anchor="middle" transform="rotate(-90 32 135)">difficulty →</text>
<rect class="bxo" x="70" y="96" width="310" height="42" opacity="0.15"/>
<text class="s ok" x="225" y="122" text-anchor="middle">useful zone: hard enough, not too hard</text>
<path class="ln dash" d="M70,190 H160 V110 H380"/>
<text class="s m" x="396" y="110">step</text>
<path class="la" d="M70,200 L380,80"/>
<text class="s ac" x="396" y="80">linear</text>
<path class="lo" d="M70,200 Q150,110 380,92"/>
<text class="s ok" x="396" y="92">log</text>
<path class="lw" d="M70,200 Q230,70 380,66"/>
<text class="s wa" x="396" y="66">too fast</text>
<circle class="fa" cx="70" cy="200" r="3"/>
<text class="s m" x="70" y="222" text-anchor="middle">start: easy</text>
</svg>
<figcaption>Difficulty admitted over time: a schedule that rises too fast wastes the easy phase, one that rises too slowly spends compute on examples the model already knows.</figcaption>
</figure>

## The practical data-centric loop

Putting it together, the loop the syllabus calls "practical data-centric loop":

```
audit → taxonomy → prioritize → fix one thing → version → retrain → compare → document → repeat
```

Concretely: (1) profile the dataset (counts, nulls, labels, duplicates, outliers, slices); (2) find label errors with a confident-learning-style margin ranking and human-verify a sample; (3) cluster near-duplicates and decide keep/merge; (4) rank outliers and triage them into drop/relabel/keep; (5) compare slice metrics to find missing or over-represented data; (6) make one change, version it, retrain, and compare at equal compute on a clean held-out set; (7) write down what changed and what happened. Automate the boring parts (profiling, dedup, ranking) and keep humans on the judgment calls (triage, adjudication, guidelines). DataPerf, DataComp and DataCLUE exist precisely because this loop needs shared benchmarks and reproducible evaluation (arXiv:2207.10062, arXiv:2304.14108, arXiv:2111.08647).

## Limitations

- **Data work is undervalued and slow.** Cascades are delayed and invisible in aggregate metrics (Sambasivan et al., CHI 2021).
- **"Ground truth" is often plural.** Subjective tasks need multiple annotations and ambiguity-aware labels; a benchmark with one annotation per image under-represents the real class distribution (arXiv:2207.06214). Datasheets exist partly because datasets encode assumptions (arXiv:1803.09010).
- **Relabeling and expert review are expensive.** Coresets and active learning exist to spend that budget well, not to make it free.
- **It is easy to overfit the benchmark.** Curating a dataset against a test set can look like progress; keep a held-out set and document every decision (DataComp's design is the antidote, arXiv:2304.14108).
- **Comparisons are confounded.** Changing data often changes compute, epochs and model capacity too; hold them fixed or report the difference honestly.
- **Pruning and dedup can drop rare-but-important data.** Semantic duplicates are not always redundant; hard examples are not always noise (arXiv:2302.06960, arXiv:2505.17799).
- **Privacy and consent are not solved by deduplication.** Dedup reduces memorization (arXiv:2202.06539) but does not replace consent, licensing or datasheet-level documentation.
- **It is a complement, not a replacement.** Model architecture and training still matter; data-centric practice just stops treating the dataset as immutable (arXiv:2403.01832).

## Sources

Primary papers and surveys used above, with links:

1. Sambasivan et al., *Data Cascades in High-Stakes AI*, CHI 2021 — https://dl.acm.org/doi/fullHtml/10.1145/3411764.3445518
2. Gebru et al., *Datasheets for Datasets*, CACM 2021 — https://arxiv.org/abs/1803.09010
3. Zha et al., *Data-centric Artificial Intelligence: A Survey* — https://arxiv.org/abs/2303.10158
4. Zha et al., *Data-centric AI: Perspectives and Challenges* — https://arxiv.org/abs/2301.04819
5. Jarrahi et al., *The Principles of Data-Centric AI* — https://arxiv.org/abs/2211.14611
6. Pushkarna et al., *Data Cards* — https://arxiv.org/abs/2204.01075
7. Jain et al., *Croissant-RAI* — https://arxiv.org/abs/2407.16883
8. Yang, Liang & Zou, *Navigating Dataset Documentations in AI* — https://arxiv.org/abs/2401.13822
9. Ehrlinger et al., *A Survey of Data Quality Measurement and Monitoring Tools* — https://arxiv.org/abs/1907.08138
10. Zhou et al., *A Survey on Data Quality Dimensions and Tools for ML* — https://arxiv.org/abs/2406.19614
11. Gadre et al., *DataComp* — https://arxiv.org/abs/2304.14108
12. Mazumder et al., *DataPerf* — https://arxiv.org/abs/2207.10062
13. Northcutt, Jiang & Chuang, *Confident Learning* — https://arxiv.org/abs/1911.00068
14. Northcutt, Athalye & Mueller, *Pervasive Label Errors in Test Sets Destabilize ML Benchmarks* — https://arxiv.org/abs/2103.14749
15. Song et al., *Learning from Noisy Labels with DNNs: A Survey* — https://arxiv.org/abs/2007.08199
16. Algan & Ulusoy, *Image Classification with Deep Learning in the Presence of Noisy Labels: A Survey* — https://arxiv.org/abs/1912.05170
17. Han et al., *A Survey of Label-noise Representation Learning* — https://arxiv.org/abs/2011.04406
18. Sikder & Batarseh, *Outlier Detection using AI: A Survey* — https://arxiv.org/abs/2112.00588
19. Miyai et al., *Generalized OOD Detection: A Survey* — https://arxiv.org/abs/2407.21794
20. Olteanu, Rossi & Yger, *Meta-survey on outlier and anomaly detection* — https://arxiv.org/abs/2312.07101
21. Lee et al., *Deduplicating Training Data Makes Language Models Better* — https://arxiv.org/abs/2107.06499
22. Abbas et al., *SemDeDup* — https://arxiv.org/abs/2303.09540
23. Kandpal, Wallace & Raffel, *Deduplicating Training Data Mitigates Privacy Risks in Language Models* — https://arxiv.org/abs/2202.06539
24. Albalak et al., *A Survey on Data Selection for Language Models* — https://arxiv.org/abs/2402.16827
25. Li et al., *A Survey on Deep Active Learning* — https://arxiv.org/abs/2405.00334
26. Wan et al., *A Survey of Dataset Refinement for Problems in Computer Vision Datasets* — https://arxiv.org/abs/2210.11717
27. Moser et al., *A Coreset Selection of Coreset Selection Literature* — https://arxiv.org/abs/2505.17799
28. Guo, Zhao & Bai, *DeepCore* — https://arxiv.org/abs/2204.08499
29. Sorscher et al., *Beyond neural scaling laws: beating power law scaling via data pruning* — https://arxiv.org/abs/2206.14486
30. Zheng et al., *Coverage-centric Coreset Selection for High Pruning Rates* — https://arxiv.org/abs/2210.15809
31. Wang, Chen & Zhu, *A Survey on Curriculum Learning* — https://arxiv.org/abs/2010.13166
32. Bengio et al., *Curriculum Learning*, ICML 2009 — https://doi.org/10.1145/1553374.1553380
33. Wang et al., *Data Selection for Language Models via Importance Resampling (DSIR)* — https://arxiv.org/abs/2302.03169
34. Schmarje et al., *Is one annotation enough?* — https://arxiv.org/abs/2207.06214
35. Xu et al., *DataCLUE* — https://arxiv.org/abs/2111.08647
36. Ayed & Hayou, *Data pruning and neural scaling laws: fundamental limitations of score-based algorithms* — https://arxiv.org/abs/2302.06960
37. Zhang et al., *Beyond Random Sampling: Efficient Language Model Pretraining via Curriculum Learning* — https://arxiv.org/abs/2506.11300
38. Park, Khang & Kim, *Model-Based Data-Centric AI* — https://arxiv.org/abs/2403.01832
39. AbdElazim, Islam & Milani, *The Human Factor in Data Cleaning* — https://arxiv.org/abs/2602.19368
40. Broder, *On the resemblance and containment of documents*, 1997; Charikar, *Similarity Estimation Techniques from Rounding Algorithms*, 2002 (foundations of MinHash/SimHash).
