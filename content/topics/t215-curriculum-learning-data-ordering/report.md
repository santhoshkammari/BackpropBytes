# 215 — Curriculum learning & data ordering

**Part:** 05 Deep Learning > Training Lifecycle & Reuse > Curriculum learning & data ordering
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## The one idea

A model sees a sequence of examples, not a set. Which example arrives when changes what it learns, how fast, and how well it ends. Curriculum learning is the deliberate control of that order; data filtering and deduplication are the same control applied before training starts. Done well, they are free wins: the same data and the same compute give a better model. Done carelessly, they quietly remove the hard or rare examples a model needs.

## Curriculum learning concept

The classic setup: a teacher orders examples from easy to hard, and the learner is exposed to an expanding prefix of that order. Bengio et al. (ICML 2009) formalized it for machine learning on shape-recognition tasks and showed that easy-first training can improve both speed and final accuracy (summarized in Soviany et al., *Curriculum Learning: A Survey*: https://arxiv.org/abs/2101.10382).

Hacohen and Weinshall (ICML 2019: https://arxiv.org/abs/1904.03626) cleanly split a curriculum into two functions:

- **Scoring function** `f: X → R` ranks examples by difficulty. The curriculum sorts by `f` ascending; the **anti-curriculum** sorts descending (`f' = -f`); the **random-curriculum** control shuffles.
- **Pacing function** `g: [M] → [N]` says how many of the sorted examples are available at iteration `i`. A mini-batch is then drawn uniformly from that prefix.

<figure class="dg">
<svg viewBox="0 0 460 330" role="img" aria-label="Curriculum pipeline: a pool of examples is scored by difficulty, sorted easiest first, cut to the first g(i) examples by the pacing function, and a mini-batch is sampled from that prefix.">
<defs><marker id="r215pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="110" y="20" width="240" height="40" rx="6"/>
<text x="230" y="45" text-anchor="middle">training pool: N examples</text>
<path class="ln" d="M230,60 V90" marker-end="url(#r215pa)"/>
<rect class="bxa" x="110" y="90" width="240" height="40" rx="6"/>
<text x="230" y="115" text-anchor="middle">score f(x): how hard is it?</text>
<path class="ln" d="M230,130 V160" marker-end="url(#r215pa)"/>
<rect class="bxa" x="110" y="160" width="240" height="40" rx="6"/>
<text x="230" y="185" text-anchor="middle">sort: easiest first</text>
<path class="ln" d="M230,200 V230" marker-end="url(#r215pa)"/>
<rect class="bxw" x="110" y="230" width="240" height="40" rx="6"/>
<text x="230" y="255" text-anchor="middle">pace g(i): keep first g(i)</text>
<path class="ln" d="M230,270 V298" marker-end="url(#r215pa)"/>
<rect class="bxo" x="110" y="298" width="240" height="26" rx="6"/>
<text x="230" y="316" text-anchor="middle">sample a mini-batch</text>
<text class="s m" x="20" y="115">teacher prior</text>
<text class="s m" x="20" y="255">how fast</text>
</svg>
<figcaption>Every curriculum is two choices: a scoring function that ranks examples, and a pacing function that says how many of the easiest ones are available at step i.</figcaption>
</figure>

Two empirical results from that paper matter:

- On CIFAR-10, CIFAR-100 and an ImageNet subset, curriculum learning reached higher accuracy faster than vanilla training, with both transfer-based and self-taught scoring.
- Random scoring performed about like vanilla. So the gain came from the *quality of the ranking*, not merely from training on a growing subset.

The theory explains why both easy-first and hard-first heuristics can work. Treat a curriculum as a prior `p` over examples that reweights the expected utility. If `p` is positively correlated with the utility of the optimal hypothesis, the landscape is reshaped so the optimum stands out more, while the global optimum itself is unchanged (Propositions 2–3 in Hacohen & Weinshall). An *ideal* curriculum uses `p_i ∝ exp(-L(X_i))` under the optimal hypothesis. Easy-first and hard-first are both useful when they correlate with that ideal in the regime you are in; neither is universally right.

## Difficulty definition

Difficulty is not a property of an example alone. There are three families:

1. **A-priori, task-side.** Sentence length for translation, sequence length for language models, number of reasoning steps for math, rare-word count. Platanios et al. (NAACL 2019: https://arxiv.org/abs/1903.09848) use source-sentence length and a rarity score `d(s) = -Σ_k log p̂(w_k)` (negative log unigram probability of the sentence).
2. **Teacher-based.** Hacohen and Weinshall score an image by the confidence of a classifier trained on features from a strong pretrained "teacher" network. Bootstrapping is the no-teacher version: train once without a curriculum, score with that model, retrain from scratch.
3. **Model-based.** Score by the *current* model: loss, likelihood, margin or uncertainty. This is what self-paced learning does, and it changes every step.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Competence over training: the allowed share of data rises from a small starting value to one. A linear schedule rises steadily; a square-root schedule rises fast early and slows later.">
<path class="ln" d="M60,220 H440"/>
<path class="ln" d="M60,220 V40"/>
<text class="s m" x="436" y="242" text-anchor="end">training step t</text>
<text class="s m" x="60" y="28" text-anchor="middle">c(t)</text>
<text class="s m" x="48" y="64" text-anchor="end">1.0</text>
<text class="s m" x="48" y="220" text-anchor="end">0</text>
<path class="gr dash" d="M60,60 H440"/>
<path class="la" d="M60,214 L380,60 H440"/>
<text class="s ac" x="392" y="50">linear</text>
<path class="lo" d="M60,214 Q150,100 250,76 T440,60"/>
<text class="s ok" x="286" y="100">root</text>
<text class="s m" x="86" y="150">allowed share of data</text>
</svg>
<figcaption>Competence c(t) is the share of the sorted data the model may sample from. Linear adds examples at a constant rate; the root form adds many early and fewer later, so each new example gets more time.</figcaption>
</figure>

Practical point: difficulty metrics disagree, and they are often confounded with length or tokenizer. A model can find a long, repetitive sentence "easy" and a short, ambiguous one "hard". The honest test is always the same: hold the pacing fixed, swap only the scoring function, and compare against the random-scoring control.

## Self-paced learning

Self-paced learning (SPL; Kumar et al., NIPS 2010, covered in https://arxiv.org/abs/2101.10382) makes the curriculum part of the objective. At each step, choose weights `v_i ∈ [0,1]` over examples:

```
min_{w, v}   Σ_i v_i · L_i(w)  +  Σ_i g(v_i; λ)
```

`g` is a self-paced regularizer and `λ` a threshold that grows over training. With the hard regularizer `g(v; λ) = -λ·v`, the optimal weight is `v_i = 1` if `L_i < λ`, else `0`: keep the examples the model already handles, drop the rest, then raise `λ` so more join. The set of used examples is always a prefix of the current-loss ranking.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Self-paced learning: examples ranked by current loss. At an early step the threshold lambda is small and only low-loss examples are used. Later lambda is larger and most examples are used.">
<text class="s m" x="80" y="26">early: small λ</text>
<rect class="bxo" x="80" y="38" width="26" height="24"/>
<rect class="bxo" x="110" y="38" width="26" height="24"/>
<rect class="bxo" x="140" y="38" width="26" height="24"/>
<rect class="bxo" x="170" y="38" width="26" height="24"/>
<rect class="bx" x="200" y="38" width="26" height="24"/>
<rect class="bx" x="230" y="38" width="26" height="24"/>
<rect class="bx" x="260" y="38" width="26" height="24"/>
<rect class="bx" x="290" y="38" width="26" height="24"/>
<rect class="bx" x="320" y="38" width="26" height="24"/>
<rect class="bx" x="350" y="38" width="26" height="24"/>
<path class="lw dash" d="M199,34 V70"/>
<text class="s wa" x="199" y="86" text-anchor="middle">λ</text>
<text class="s m" x="80" y="136">later: large λ</text>
<rect class="bxo" x="80" y="148" width="26" height="24"/>
<rect class="bxo" x="110" y="148" width="26" height="24"/>
<rect class="bxo" x="140" y="148" width="26" height="24"/>
<rect class="bxo" x="170" y="148" width="26" height="24"/>
<rect class="bxo" x="200" y="148" width="26" height="24"/>
<rect class="bxo" x="230" y="148" width="26" height="24"/>
<rect class="bxo" x="260" y="148" width="26" height="24"/>
<rect class="bxo" x="290" y="148" width="26" height="24"/>
<rect class="bx" x="320" y="148" width="26" height="24"/>
<rect class="bx" x="350" y="148" width="26" height="24"/>
<path class="lw dash" d="M319,144 V180"/>
<text class="s wa" x="319" y="196" text-anchor="middle">λ</text>
<text class="s m" x="80" y="230">examples ranked by current loss →</text>
</svg>
<figcaption>SPL keeps every example whose current loss is below a threshold, then raises the threshold. Green = used. The curriculum is driven by the model's own state, not a fixed prior.</figcaption>
</figure>

The distinction that matters: SPL ranks by the *current* hypothesis, while classical curriculum learning ranks by a fixed prior aimed at the *target* hypothesis. Hacohen and Weinshall point out that this is exactly why SPL (easy-first w.r.t. current loss) and hard-example mining (hard-first w.r.t. current loss) can both report wins. Hybrids such as self-paced curriculum learning (SPCL; Jiang et al., AAAI 2015) combine a predefined difficulty order with a self-paced constraint.

## Anti-curriculum

Anti-curriculum shows the hardest examples first. It sounds wrong, and sometimes it is; sometimes it wins.

Wu, Dyer and Neyshabur (ICLR 2021: https://arxiv.org/abs/2012.03107) ran thousands of orderings on CIFAR-10 and CIFAR-100 across three regimes (curriculum, anti-curriculum, random-curriculum, where the dataset grows over time in all of them). Their findings:

- On standard benchmarks, curricula had only marginal benefits. Random ordering matched or beat both curriculum and anti-curriculum.
- The apparent benefit was almost entirely due to the **dynamic training-set size** (starting small and growing), not to the order.
- Curriculum, but not anti-curriculum, helped with a **limited training-time budget** and with **label noise** (they tested 20%, 40%, 60% and 80% randomly permuted labels).

They also measured an "implicit curriculum": models learn examples in a highly consistent order regardless of architecture or optimizer, and a complexity score (c-score) predicts that order. So a random order already contains a lot of the structure a curriculum tries to impose.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Three regimes. On clean data with enough time, curriculum, anti-curriculum and random order score about the same. With a short time budget or noisy labels, easy-first curriculum beats the others.">
<text class="h" x="20" y="26">When does easy-first help?</text>
<circle class="fm" cx="30" cy="62" r="5"/>
<text x="46" y="67">clean data, full time budget</text>
<text class="m" x="300" y="67">≈ random</text>
<circle class="fw" cx="30" cy="112" r="5"/>
<text x="46" y="117">short time budget</text>
<text class="ok" x="300" y="117">curriculum wins</text>
<circle class="fw" cx="30" cy="162" r="5"/>
<text x="46" y="167">noisy labels, 20–80%</text>
<text class="ok" x="300" y="167">curriculum wins</text>
<text class="s m" x="20" y="208">anti-curriculum rarely beats both; random is the baseline to beat</text>
</svg>
<figcaption>Ordering is not a free lunch on clean benchmarks. It pays off when the model is short on time or the data is noisy, which is exactly the practical regime.</figcaption>
</figure>

The reconciliation is the correlation argument from the previous section: a curriculum helps when its prior correlates with the ideal utility. With noisy labels, hard examples early amplify noise, so easy-first is safer. With a tight budget, easy examples produce faster loss reduction. On clean data with plenty of steps, the model eventually learns everything, so the order washes out.

## Optimal data ordering

Once you accept that order matters, "what is the best order?" becomes an optimization question.

**Theory.** SGD with random reshuffling iterates over permutations. Mohtashami, Stich and Jaggi (https://arxiv.org/abs/2202.01838) derive convergence bounds that depend on the chosen sequence of permutations, recovering the random-reshuffling bound as a special case. They show structured shuffling helps when the data has levels of abstraction (tasks, classes, augmentations), and a greedy order-selection algorithm beats random reshuffling by more than 14% accuracy in their experiments.

**Domain mixtures.** For multi-task or multi-domain data, the question is "what fraction of each domain?" DoReMi (Xie et al., NeurIPS 2023: https://arxiv.org/abs/2305.10429) trains a small proxy model with Group DRO over domains, which up-weights domains the proxy is worst at, and uses the resulting domain weights to train the full model. On the Pile it reached baseline downstream accuracy 2.6× faster and improved it by 6.5 points; the proxy can be much smaller than the target model.

**LLMs.** Curriculum results at scale are famously inconsistent. Jha et al. (*Generative Curriculum Learning*: https://arxiv.org/abs/2612.04319) reproduce this: a method that gains 6 percentage points on one corpus loses 6 on another, and uniform sampling is the only robust choice across corpora. Their fix is to stop ordering an arbitrary corpus and instead *generate* data in stages (math problems rewritten by grade level 1→7), which beat uniform sampling of the same data by 3–6 points on GSM8K and MATH-500 pass@8 at 0.6B and 1.7B parameters. Jia et al. (https://arxiv.org/abs/2510.19099) disentangle problem-side difficulty metrics (reasoning depth, symbolic density) from model-side ones (uncertainty, confidence, surprisal) and note that many prior comparisons confound ordering with online sampling or reward shaping.

## Scheduling implementation

The pacing function is where a curriculum becomes code. Hacohen and Weinshall evaluate three staircase forms, with `N` examples, `M` iterations, starting fraction `s`, growth factor `inc`, and step length `L`:

- **Fixed exponential:** `g(i) = min(s · inc^(⌊i/L⌋), 1) · N`
- **Varied exponential:** same, but `L` changes per step.
- **Single step:** `g(i) = s^(1[i < L]) · N` (easy prefix, then everything).

Platanios et al. use competence instead: `c(t) = min(1, t(1-c0)/T + c0)` for the linear form, and root forms where `dc/dt = P/c`, i.e. `c` grows like `√t`. `c0` is the starting competence and `T` the step at which the curriculum ends.

Implementation notes that survive contact with real training:

- Precompute scores once, sort once, store indices; each step sample from `sorted[:int(g(i)·N)]`. Keep the class (or domain) balance of the prefix equal to the full set, otherwise the curriculum silently changes the label distribution.
- Changing the data fraction changes the *effective* learning rate (fewer examples, same batch size, more repeats). Hacohen and Weinshall had to tune the learning rate separately per pacing condition. If you skip this, you may be measuring an LR change, not a curriculum.
- Re-scoring every step (SPL) is expensive. Most large-scale curricula instead use stages: sequence length (short → long), domain mixtures, or a final annealing phase on the highest-quality data.
- Log the active fraction and the mean difficulty of each batch. A curriculum that never reaches 100% is a bug, and a fraction that jumps is a sampler bug.
- Always run the **random-order control with the same pacing**. Without it you cannot separate "ordering" from "training on a growing subset".

## Data quality filtering

Filtering is curriculum learning with a step function that never relaxes: some examples are simply never shown.

**Heuristic rules.** The C4 pipeline (Raffel et al., JMLR 2020: https://arxiv.org/abs/1910.10683) is the canonical example. It keeps only lines ending in terminal punctuation, drops pages with fewer than 3 sentences or lines under 5 words, drops pages containing bad-word lists, "Javascript" warnings, "lorem ipsum", or a curly bracket, strips Wikipedia citation markers and boilerplate ("terms of use", "privacy policy", "use cookies"), requires English with probability ≥ 0.99, and removes repeated three-sentence spans.

**Model-based scoring.** Train a classifier to separate "good" from "bad" documents and keep the top percentile. DCLM (Li et al.: https://arxiv.org/abs/2406.11794) compared pagerank, SemDeDup, BGE-feature classifiers, LLM judging, perplexity, top-k logits and fastText on a 240T-token pool. A fastText classifier trained with instruction data (OpenHermes 2.5 + ELI5) as positives scored 30.2 CORE versus 27.5 for a RefinedWeb reproduction at the 1B scale, the best of the set. QuRating (Wettig et al., ICML 2024: https://arxiv.org/abs/2402.09739) instead rates documents on four human qualities (writing style, required expertise, facts & trivia, educational value), trains a rater, and finds the educational-value model performs like uniform sampling for 50% more steps.

The danger is asymmetric: a filter that keeps 10% of the data can look great on a small model and still delete the only examples of a rare domain. Evaluate a filter by training on its output, not by inspecting its scores, and check per-domain recall.

## Deduplication

Duplicates are not just wasted compute. Lee et al. (ACL 2022: https://arxiv.org/abs/2107.06499) showed that:

- All four common NLP datasets they studied contained duplicates, including repeated substrings, and their validation sets overlapped the training data (over 4% of the validation set of standard datasets).
- Over 1% of unprompted model output was copied verbatim from training data; deduplication reduced memorized output by 10×.
- Exact substring deduplication removed 7.18% of the tokens in C4, including one 61-word sentence repeated more than 60,000 times, and models trained on the deduplicated data needed fewer steps for equal or better accuracy.

Their two tools are exact substring matching (suffix array over the whole corpus) and approximate document matching (MinHash / n-gram overlap). FineWeb (Penedo et al.: https://arxiv.org/abs/2406.17557) documents the near-duplicate recipe: 5-grams from a word tokenizer, 112 hash functions in 14 buckets of 8, documents ≥ 75% similar marked duplicates, then transitive clustering and one random survivor per cluster.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Near-duplicate documents are clustered together, then one copy is kept and the other four are removed.">
<rect class="bx dash" x="26" y="28" width="122" height="138" rx="8"/>
<rect class="bx" x="40" y="40" width="94" height="14"/>
<rect class="bx" x="40" y="62" width="94" height="14"/>
<rect class="bx" x="40" y="84" width="94" height="14"/>
<rect class="bx" x="40" y="106" width="94" height="14"/>
<rect class="bx" x="40" y="128" width="94" height="14"/>
<text class="s m" x="87" y="184" text-anchor="middle">5 near-copies</text>
<path class="ln" d="M156,97 H300" marker-end="url(#r215da)"/>
<text class="s m" x="228" y="86" text-anchor="middle">cluster</text>
<rect class="bxo" x="318" y="84" width="94" height="26"/>
<text class="s" x="365" y="101" text-anchor="middle">1 doc</text>
<text class="s ok" x="365" y="126" text-anchor="middle">keep 1</text>
<text class="s wa" x="365" y="146" text-anchor="middle">remove 4</text>
<defs><marker id="r215da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Near-duplicates are grouped (MinHash plus transitive clustering), then one document per cluster is kept. Exact-substring dedup handles repeated fragments inside otherwise different documents.</figcaption>
</figure>

One counter-intuitive lesson from FineWeb: global deduplication across all 96 crawls removed up to 90% of the oldest snapshots, and the surviving data was *worse* than what was removed (more ads, keyword lists, bad formatting). They switched to deduplicating each snapshot independently. Deduplication is not monotone: removing more is not automatically better.

## Multi-task training

The same question at the domain level: which task gets sampled when. Static mixtures are a curriculum with a flat pacing function; DoReMi tunes the mixture; graduated mixtures (start broad, end on the target domain) are a curriculum over tasks. The evaluation discipline is identical: compare against a uniform-mixture control at the same token budget.

## How to tell it worked

- **Control for pacing.** Random order, same growing subset, same LR tuning.
- **Report final metric and steps-to-target**, not just curves.
- **Hold out a clean validation set**, deduplicated against training, or you are measuring memorization.
- **Check per-domain and per-difficulty slices.** A curriculum can raise the average while dropping the tail.
- **Run the null experiment first.** On clean data with a generous budget, expect no effect; if you see a large one, suspect a confound (LR, effective epochs, leakage).

## Sources

- Hacohen, Weinshall. *On the Power of Curriculum Learning in Training Deep Networks.* ICML 2019. https://arxiv.org/abs/1904.03626
- Wu, Dyer, Neyshabur. *When Do Curricula Work?* ICLR 2021. https://arxiv.org/abs/2012.03107
- Platanios et al. *Competence-based Curriculum Learning for Neural Machine Translation.* NAACL 2019. https://arxiv.org/abs/1903.09848
- Soviany et al. *Curriculum Learning: A Survey.* https://arxiv.org/abs/2101.10382
- Mohtashami, Stich, Jaggi. *Characterizing & Finding Good Data Orderings for Fast Convergence of Sequential Gradient Methods.* https://arxiv.org/abs/2202.01838
- Xie et al. *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining.* NeurIPS 2023. https://arxiv.org/abs/2305.10429
- Lee et al. *Deduplicating Training Data Makes Language Models Better.* ACL 2022. https://arxiv.org/abs/2107.06499
- Penedo et al. *The FineWeb Datasets.* https://arxiv.org/abs/2406.17557
- Li et al. *DataComp-LM (DCLM).* https://arxiv.org/abs/2406.11794
- Raffel et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (C4).* JMLR 2020. https://arxiv.org/abs/1910.10683
- Wettig et al. *QuRating: Selecting High-Quality Data for Training Language Models.* ICML 2024. https://arxiv.org/abs/2402.09739
- Jia et al. *What Makes a Good Curriculum? Disentangling the Effects of Data Ordering on LLM Mathematical Reasoning.* https://arxiv.org/abs/2510.19099
- Jha et al. *Generative Curriculum Learning.* https://arxiv.org/abs/2612.04319
