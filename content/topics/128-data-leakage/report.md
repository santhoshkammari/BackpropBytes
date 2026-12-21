# 128 — Data leakage

**Part:** 04 Classical Machine Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Data leakage is information about the target, or about the test set, that is present while the model is built but absent when the model is used. It is the failure that looks like success: nothing crashes, the score goes up, and the bill arrives later, when the model meets a genuinely new case.

Kaufman, Rosset, Perlich and Stitelman (2012, ACM TKDD) formalized it for data mining as a violation of the separation between *learning* and *prediction*. Their framing is still the best one: leakage is not overfitting. Overfitting is a model too flexible for its sample, and it shows up as a train/test gap *inside one distribution*. Leakage is the distribution itself being wrong: the test rows are not what the model will see, or a feature carries the answer. A leaked model can show no overfitting at all and still be useless.

Kapoor and Narayanan (2023, *Patterns*) surveyed ML across the sciences and gave the modern taxonomy: **8 leakage types in 3 groups**, found in **294 papers across 17 fields**. The groups are the useful mental model:

- **L1** train and test were not separated;
- **L2** the features are illegitimate (they carry target information that will not exist at prediction time);
- **L3** training and deployment distributions do not match.

Why "silent killer": it does not raise an exception. It raises a number.

The operational test I keep using: **write the prediction moment down.** Who predicts, for whom, when, and what is on the desk at that second? A feature is legitimate only if it would be there, for a new case, at that moment. "Would I know this at 9am tomorrow?" kills most leaks before any code runs.

## The leak family

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Leakage splits into three groups. L1 means train and test were not separated: no test set, preprocessing on all rows, feature selection on all rows, duplicate rows. L2 means illegitimate features: label proxies, future values, ID or site markers. L3 means training and deployment differ: time order, the same group on both sides, sampling bias.">
<defs><marker id="d128a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The leakage family</text>
<rect class="bxa" x="176" y="38" width="128" height="32" rx="6"/>
<text x="240" y="59" text-anchor="middle">Leakage</text>
<path class="ln" d="M240,70 V84 H88 V100" marker-end="url(#d128a)"/>
<path class="ln" d="M240,70 V100" marker-end="url(#d128a)"/>
<path class="ln" d="M240,84 H392 V100" marker-end="url(#d128a)"/>
<rect class="bx" x="20" y="100" width="136" height="32" rx="6"/>
<text x="88" y="121" text-anchor="middle">L1 split</text>
<rect class="bx" x="172" y="100" width="136" height="32" rx="6"/>
<text x="240" y="121" text-anchor="middle">L2 features</text>
<rect class="bx" x="324" y="100" width="136" height="32" rx="6"/>
<text x="392" y="121" text-anchor="middle">L3 distribution</text>
<text class="s" x="88" y="154" text-anchor="middle">no test set</text>
<text class="s" x="88" y="172" text-anchor="middle">preprocess on all</text>
<text class="s" x="88" y="190" text-anchor="middle">select on all</text>
<text class="s" x="88" y="208" text-anchor="middle">duplicate rows</text>
<text class="s" x="240" y="154" text-anchor="middle">label proxy</text>
<text class="s" x="240" y="172" text-anchor="middle">future value</text>
<text class="s" x="240" y="190" text-anchor="middle">ID or site mark</text>
<text class="s" x="392" y="154" text-anchor="middle">time order</text>
<text class="s" x="392" y="172" text-anchor="middle">same group</text>
<text class="s" x="392" y="190" text-anchor="middle">sampling bias</text>
<text class="s m" x="240" y="242" text-anchor="middle">8 types, 3 groups (Kapoor and Narayanan 2023)</text>
<text class="s m" x="240" y="262" text-anchor="middle">each type needs its own check</text>
</svg>
<figcaption>The three groups answer three questions: was the test set kept apart, could the feature exist before the label, and is the test set drawn like the deployment set?</figcaption>
</figure>

The eight types, in the survey's naming:

| Group | Type | What it looks like |
|---|---|---|
| L1 | no test set | every row is used to fit and to report |
| L1 | preprocessing on train + test | scaler, imputer, encoder fit on all rows |
| L1 | feature selection on train + test | the top-k columns were chosen with the test labels |
| L1 | duplicates | the same row (or its near copy) sits on both sides |
| L2 | illegitimate features | discharge code, treatment, future measurement, ID |
| L3 | temporal leakage | a random split of time-ordered rows |
| L3 | nonindependence | images of one patient, documents of one author |
| L3 | sampling bias | one hospital, one scanner, case-control sampling |

The groups are really three questions:

1. Did the test set exist, and was it untouched? (L1)
2. Could this feature exist before the label? (L2)
3. Is the test set drawn like the deployment set? (L3)

Wikipedia's article cuts the same animal differently: **feature leakage** (the duplicate-label, proxy and label cases) versus **training-example leakage** (premature featurization, duplicate rows, and non-IID data such as time or group leakage). The cut matters only because each type has a different detector.

## Cross-validation and the leakage trap

Cross-validation is a promise: each fold's test block is "new data". The promise assumes rows are independent and identically distributed. Real data breaks that in two ways, and both are invisible to `cross_val_score`. (The section's long read on cross-validation covers the split-choice tree; this note zooms in on the leakage corner of it.)

### Groups: one entity, many rows

ChestX-ray14 has **112,120 images from 30,805 patients**. An image-level random split puts several images of the same patient in train and several in test. The model can then learn "this patient" instead of "this disease", and the score measures recognition, not generalization. `GroupKFold` keeps a group whole; the group is whatever the deployment unit is: patient, user, document, session, device.

Zech et al. (2018) made the consequence concrete across three hospital systems (NIH, Mount Sinai, Indiana). A CNN could identify the **hospital system** from a radiograph with **99.95%** (NIH) and **99.98%** (MSH) accuracy, and a trivial model that only used each hospital's pneumonia prevalence reached **AUC 0.861** on the joint test set. Their pneumonia models did better on internal than on external data in 3 of 5 comparisons; the jointly trained model scored **0.931 internally versus 0.815 at Indiana**. The model was reading the site (scanner, laterality token, inverted palette), not just the lung.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: a random split by image puts some images of patient A and patient B in train and some in test, so the same patient is on both sides. Bottom: a group split by patient keeps all of A in train and all of B in test.">
<text class="h" x="20" y="22">Random split by image</text>
<text class="s m" x="20" y="61">patient A</text>
<rect class="bx" x="96" y="42" width="30" height="30" rx="3"/>
<rect class="bx" x="132" y="42" width="30" height="30" rx="3"/>
<rect class="bxw" x="168" y="42" width="30" height="30" rx="3"/>
<rect class="bx" x="204" y="42" width="30" height="30" rx="3"/>
<rect class="bxw" x="240" y="42" width="30" height="30" rx="3"/>
<text class="s m" x="20" y="111">patient B</text>
<rect class="bxw" x="96" y="92" width="30" height="30" rx="3"/>
<rect class="bx" x="132" y="92" width="30" height="30" rx="3"/>
<rect class="bxw" x="168" y="92" width="30" height="30" rx="3"/>
<rect class="bx" x="204" y="92" width="30" height="30" rx="3"/>
<rect class="bxw" x="240" y="92" width="30" height="30" rx="3"/>
<text class="s wa" x="292" y="61">A's images in both</text>
<text class="s wa" x="292" y="79">train and test</text>
<rect class="bx" x="96" y="140" width="16" height="16" rx="2"/>
<text class="s" x="118" y="153">train</text>
<rect class="bxw" x="180" y="140" width="16" height="16" rx="2"/>
<text class="s" x="202" y="153">test</text>
<text class="s m" x="260" y="153">one image = one row</text>
<path class="gr" d="M20,172 H460"/>
<text class="h" x="20" y="198">Group split by patient</text>
<text class="s m" x="20" y="237">patient A</text>
<rect class="bx" x="96" y="218" width="30" height="30" rx="3"/>
<rect class="bx" x="132" y="218" width="30" height="30" rx="3"/>
<rect class="bx" x="168" y="218" width="30" height="30" rx="3"/>
<rect class="bx" x="204" y="218" width="30" height="30" rx="3"/>
<rect class="bx" x="240" y="218" width="30" height="30" rx="3"/>
<text class="s m" x="20" y="285">patient B</text>
<rect class="bxw" x="96" y="266" width="30" height="30" rx="3"/>
<rect class="bxw" x="132" y="266" width="30" height="30" rx="3"/>
<rect class="bxw" x="168" y="266" width="30" height="30" rx="3"/>
<rect class="bxw" x="204" y="266" width="30" height="30" rx="3"/>
<rect class="bxw" x="240" y="266" width="30" height="30" rx="3"/>
<text class="s ok" x="292" y="237">all of A in train</text>
<text class="s ok" x="292" y="285">all of B in test</text>
</svg>
<figcaption>If one entity produces many rows, split by entity, not by row.</figcaption>
</figure>

### Time: the future is in the training set

Shuffling time-ordered rows lets the model interpolate between the future and the past. scikit-learn's cross-validation guide says it plainly: for time-ordered data, shuffle before splitting and the score is optimistic. `TimeSeriesSplit` uses an expanding window and always trains on the past.

Purging and embargo (López de Prado, 2018; implemented in skfolio's `CombinatorialPurgedCV`) handle the subtler version. If a label at time *t* is built from a window `[t, t+h]`, a training row just before the test block may share that window with a test row. **Purging** removes training observations whose label window overlaps any test label window. **Embargo** additionally removes training observations immediately after the test block, because serial correlation makes them near-copies of the test rows.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Three timelines of ten slots. Random KFold puts test slots between train slots, so both past and future train the model. A time split puts train on the left and test on the right. Purged and embargoed CV leaves a gap before the test block (purge) and after it (embargo) before training resumes.">
<text class="h" x="20" y="22">What a fold may see</text>
<text class="s m" x="20" y="46">random KFold</text>
<rect class="bx" x="40" y="54" width="36" height="24"/>
<rect class="bx" x="80" y="54" width="36" height="24"/>
<rect class="bxa" x="120" y="54" width="36" height="24"/>
<rect class="bx" x="160" y="54" width="36" height="24"/>
<rect class="bx" x="200" y="54" width="36" height="24"/>
<rect class="bx" x="240" y="54" width="36" height="24"/>
<rect class="bx" x="280" y="54" width="36" height="24"/>
<rect class="bxa" x="320" y="54" width="36" height="24"/>
<rect class="bx" x="360" y="54" width="36" height="24"/>
<rect class="bx" x="400" y="54" width="36" height="24"/>
<text class="s wa" x="440" y="71">future</text>
<text class="s m" x="20" y="112">time split</text>
<rect class="bx" x="40" y="120" width="36" height="24"/>
<rect class="bx" x="80" y="120" width="36" height="24"/>
<rect class="bx" x="120" y="120" width="36" height="24"/>
<rect class="bx" x="160" y="120" width="36" height="24"/>
<rect class="bx" x="200" y="120" width="36" height="24"/>
<rect class="bx" x="240" y="120" width="36" height="24"/>
<rect class="bx" x="280" y="120" width="36" height="24"/>
<rect class="bxa" x="320" y="120" width="36" height="24"/>
<rect class="bxa" x="360" y="120" width="36" height="24"/>
<rect class="bxa" x="400" y="120" width="36" height="24"/>
<text class="s ok" x="440" y="137">past only</text>
<text class="s m" x="20" y="178">purged + embargo</text>
<rect class="bx" x="40" y="186" width="36" height="24"/>
<rect class="bx" x="80" y="186" width="36" height="24"/>
<rect class="bx" x="120" y="186" width="36" height="24"/>
<rect class="bx" x="160" y="186" width="36" height="24"/>
<rect class="bx" x="200" y="186" width="36" height="24"/>
<rect class="bxw dash" x="240" y="186" width="36" height="24"/>
<rect class="bxa" x="280" y="186" width="36" height="24"/>
<rect class="bxa" x="320" y="186" width="36" height="24"/>
<rect class="bxw dash" x="360" y="186" width="36" height="24"/>
<rect class="bx" x="400" y="186" width="36" height="24"/>
<text class="s wa" x="258" y="228" text-anchor="middle">purge</text>
<text class="s wa" x="378" y="228" text-anchor="middle">embargo</text>
<text class="s m" x="20" y="250">dashed = removed train rows: label overlaps test, or comes right after it</text>
</svg>
<figcaption>A time split fixes the obvious direction; purging and embargo fix the overlap between neighbouring labels.</figcaption>
</figure>

### Tuning: the test set that becomes a training set

If the same CV loop picks the hyperparameters and reports the score, the reported number is the maximum of many noisy estimates and is biased upward. **Nested CV** separates them: the inner loop selects, the outer loop estimates. The same logic applies to a held-out test set that is reused for a hundred decisions; every look is a bit of training.

## The preprocessing trap

The clean demonstration is scikit-learn's own. Take 200 samples, 10,000 random features, random binary labels, `SelectKBest(k=25)` and a gradient-boosted classifier. Select the 25 features using all rows, then split and score: **accuracy 0.76**. Split first and select on the train rows only: **0.50**, which is chance. A pipeline cross-validated on the full data gives **0.43 ± 0.05**. With pure noise, "feature selection" produced a model that looked 26 points better than chance, because the selector saw the test labels while ranking.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Top row: transform all rows, then split, then score. Because test rows shaped the transform, the score is too high. Bottom row: split, then fit on train, then score; test rows are only transformed. A box below gives the concrete numbers with random labels: 0.76 for the wrong order and 0.50 for the right one.">
<defs><marker id="d128p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Order of operations</text>
<text class="s m" x="20" y="46">wrong</text>
<rect class="bxw" x="70" y="32" width="110" height="34" rx="5"/>
<text x="125" y="54" text-anchor="middle">transform all</text>
<path class="ln" d="M180,49 H210" marker-end="url(#d128p)"/>
<rect class="bxw" x="210" y="32" width="110" height="34" rx="5"/>
<text x="265" y="54" text-anchor="middle">split</text>
<path class="ln" d="M320,49 H350" marker-end="url(#d128p)"/>
<rect class="bxw" x="350" y="32" width="110" height="34" rx="5"/>
<text x="405" y="54" text-anchor="middle">score</text>
<text class="s wa" x="70" y="84">test rows shaped the transform,</text>
<text class="s wa" x="70" y="100">so the score is optimistic</text>
<text class="s m" x="20" y="120">right</text>
<rect class="bxo" x="70" y="106" width="110" height="34" rx="5"/>
<text x="125" y="128" text-anchor="middle">split</text>
<path class="ln" d="M180,123 H210" marker-end="url(#d128p)"/>
<rect class="bxo" x="210" y="106" width="110" height="34" rx="5"/>
<text x="265" y="128" text-anchor="middle">fit on train</text>
<path class="ln" d="M320,123 H350" marker-end="url(#d128p)"/>
<rect class="bxo" x="350" y="106" width="110" height="34" rx="5"/>
<text x="405" y="128" text-anchor="middle">score</text>
<text class="s ok" x="70" y="158">test is only transformed, never fitted</text>
<rect class="bx" x="70" y="180" width="390" height="58" rx="5"/>
<text class="s" x="84" y="202">random labels, 10,000 features, 25 selected:</text>
<text class="s wa" x="84" y="222">transform all: 0.76</text>
<text class="s ok" x="220" y="222">fit on train: 0.50</text>
</svg>
<figcaption>Anything that learns from data is part of the model, so it belongs inside the fold.</figcaption>
</figure>

The same trap in other costumes:

- **Scaler / imputer**: the mean and median include test rows. Small effect, still information.
- **PCA or any decomposition**: components learned from all rows.
- **Target encoding**: the deadliest, because each row's encoding is computed from its own target. Needs out-of-fold encoding with smoothing.
- **Oversampling / SMOTE**: synthetic points built from test rows, or copies across the boundary.
- **Outlier removal**: dropping rows by a statistic computed on test.
- **Text vectorizer**: the vocabulary is fit on all documents.
- **Feature selection, tuning, threshold choice**: all of them choose using the data they will be scored on.

The mechanical fix is `Pipeline` plus `GridSearchCV` inside. The conceptual fix is one sentence: **anything that learns from data is part of the model, so it goes inside the fold**. A scaler is a model. A selector is a model. A tokenizer's vocabulary is a model.

A pipeline does *not* fix the split itself (groups, time), duplicates, a feature that is a consequence of the label, or the dataset's sampling bias. Those need a human who knows where the data came from.

## Answer keys hidden in features

Some features are not predictors of the label; they are consequences of it.

- A hospital **discharge summary** is written after the diagnosis.
- A fraud table's **chargeback** field appears after the fraud.
- **Treatment given** appears after the disease.
- **Days in hospital** is a result of being sick.
- A **biopsy result** is the label with a different name.

Then there are proxies: not the label, but a near-perfect correlate. IDs are the classic. Row index, timestamp, file path, accession number, scanner model, hospital site, a laterality token burned into the image. Zech's hospital-system CNN is exactly this: the model reads a metal token or an inverted palette, not a lung.

How to find them without reading 500 columns:

- **Single-feature AUC / mutual information** against the target. Anything above roughly 0.9 is a checkpoint, not a feature.
- **Depth-1 tree per feature**: the top splits are a quick ranking.
- **Permutation importance** on the fitted model (next section).
- **Values per class**: print a few rows grouped by label. If one value only ever appears with one class, ask when it is recorded.
- **The write-time test**: for every column, find the table/event it comes from and when it is written. Write time after prediction time means drop it or lag it.
- **The new-case test**: would a genuinely new case have this value at prediction time?

Label leakage has a text version too. In NLP, the answer can sit in the context; in LLM work, benchmark questions can sit in the pretraining crawl. Same disease, different scale.

## Feature importance for forensics

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Horizontal bars of permutation importance: discharge_code is far longer than age, billing_amount and days_in_hospital. A note says discharge_code is written after the outcome, so it is an answer key, not a predictor.">
<text class="h" x="20" y="22">Which feature carries the model?</text>
<text class="s m" x="20" y="42">score drop when one column is shuffled</text>
<text class="s mono" x="150" y="74" text-anchor="end">discharge_code</text>
<rect class="bxw" x="160" y="58" width="280" height="18" rx="2"/>
<text class="s mono" x="150" y="110" text-anchor="end">days_in_hospital</text>
<rect class="bx" x="160" y="94" width="52" height="18" rx="2"/>
<text class="s mono" x="150" y="146" text-anchor="end">age</text>
<rect class="bx" x="160" y="130" width="22" height="18" rx="2"/>
<text class="s mono" x="150" y="182" text-anchor="end">billing_amount</text>
<rect class="bx" x="160" y="166" width="12" height="18" rx="2"/>
<text class="s wa" x="20" y="220">discharge_code is written after the outcome:</text>
<text class="s wa" x="20" y="238">an answer key, not a predictor.</text>
<text class="s m" x="20" y="262">cross-check with drop-column importance and SHAP</text>
</svg>
<figcaption>When one feature dwarfs the rest, the question is not "how do we get more of it" but "when is it recorded".</figcaption>
</figure>

Permutation importance shuffles one column and measures the score drop; it is model-agnostic and lives in scikit-learn as `permutation_importance`. Mean decrease in impurity (the default tree importance) is biased toward high-cardinality features and is computed on training data, so it is a poor leak detector.

The diagnostic pattern: importance is a story about where the model gets its power. If `discharge_code` is far ahead of everything else, the model is a lookup of the answer key. Cross-check with:

- **Drop-column importance** (refit without the feature): a leaked feature usually costs little true performance but a lot of fake score.
- **Importance on an external test set** versus train.
- **SHAP** for row-level inspection: which rows are "decided" by the suspicious feature?
- If `patient_id` tops the list, it is group leakage, not a discovery.

## Adversarial validation

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Train rows labelled 1 and test rows labelled 0 go into a classifier. If its AUC is about 0.5 the distributions match and random cross-validation is honest. If AUC is high the distributions differ and the cross-validation score will not transfer. Then sort by predicted test-likeness to build a validation set and read the importances.">
<defs><marker id="d128v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Can a model tell train from test?</text>
<rect class="bx" x="20" y="38" width="120" height="30" rx="5"/>
<text x="80" y="58" text-anchor="middle">train rows, label 1</text>
<rect class="bx" x="20" y="76" width="120" height="30" rx="5"/>
<text x="80" y="96" text-anchor="middle">test rows, label 0</text>
<path class="ln" d="M140,53 H180" marker-end="url(#d128v)"/>
<path class="ln" d="M140,91 H180" marker-end="url(#d128v)"/>
<rect class="bxa" x="180" y="48" width="120" height="48" rx="5"/>
<text x="240" y="77" text-anchor="middle">classifier</text>
<path class="ln" d="M300,72 H330" marker-end="url(#d128v)"/>
<text class="s m" x="336" y="77">AUC</text>
<rect class="bxo" x="20" y="120" width="210" height="70" rx="5"/>
<text class="h ok" x="32" y="144">AUC about 0.5</text>
<text class="s" x="32" y="164">same distribution</text>
<text class="s" x="32" y="180">random CV is honest</text>
<rect class="bxw" x="250" y="120" width="210" height="70" rx="5"/>
<text class="h wa" x="262" y="144">AUC high</text>
<text class="s" x="262" y="164">train and test differ</text>
<text class="s" x="262" y="180">CV will not transfer</text>
<text class="s m" x="20" y="220">Then: sort rows by P(test), keep the top as a validation set,</text>
<text class="s m" x="20" y="238">and read the importances to find the drifting feature.</text>
</svg>
<figcaption>Adversarial validation turns "are train and test the same?" into an ordinary classifier score.</figcaption>
</figure>

The idea (Zając, FastML, 2016): label train rows 1 and test rows 0, fit a classifier, and ask how well it can tell them apart. **AUC 0.5** means the sets are indistinguishable and random CV is honest. **AUC 0.9** means they come from different distributions, so a random fold is not a sample of "new data".

Four uses:

1. **Diagnose a shift** before trusting CV.
2. **Build a validation set**: rank training rows by `P(test)` and take the top ones. If the model can separate, this validation tracks the test set better than a random split.
3. **Locate the drifting feature**: the classifier's importances point at the column that differs. Sometimes it is a leak (an ID, a post-hoc field), sometimes a real shift (new machine, new population, later time), sometimes a collection artifact.
4. **Monitor**: rerun train versus production and watch the AUC.

Hamel Husain (2024) uses the same procedure for AI products and gives a practical warning line: an AUC around **0.6 or more** means the distributions have drifted enough to investigate.

Caveat: adversarial validation detects a difference, not its cause. It cannot tell a leak from a legitimate shift. It narrows the search to a few features; the human decides.

## Where leakage hides

| Where | Typical form | Detector |
|---|---|---|
| Split | duplicate or near-duplicate rows on both sides | hash rows, near-duplicate search, group IDs |
| Split | random split of time-ordered rows | sort by time, `TimeSeriesSplit` |
| Split | same patient, user, document or device on both sides | `GroupKFold` with the deployment unit |
| Split | sampling: one hospital, one scanner, case-control | compare distributions, adversarial validation |
| Preprocess | scaler, imputer, PCA, encoder, selector, resampler fit before the split | `Pipeline`; grep for `.fit(` outside the fold |
| Feature | label consequence: discharge code, treatment, length of stay | write-time audit, single-feature AUC |
| Feature | ID, site, scanner, file path as a proxy | permutation importance, value inspection |
| Feature | future values in a time series | point-in-time join at the label timestamp |
| Evaluation | tuning or peeking on the test set | nested CV, pre-registered metric |
| Evaluation | benchmark contamination | check overlap with pretraining data |
| Deployment | train/serve skew, different population | monitor input drift, adversarial validation |

## Detection playbook

**Before modeling**

1. Write the prediction moment and the model info sheet (Kapoor and Narayanan provide 21 questions).
2. List every table and its write time. Drop or lag post-outcome columns.
3. Deduplicate, *then* split by group and time.
4. Put every learned transform in a pipeline.

**While modeling**

5. Random-label sanity check: shuffle `y`; the score must fall to chance (for small n, to the majority baseline).
6. Single-feature scan.
7. Adversarial validation, train versus test.
8. Permutation importance of the final model.

**After**

9. External validation: another site, a later period.
10. Compare CV with that external number. A large gap is the leak's signature.
11. Monitor in production.

## Case studies

**Civil war prediction.** Kapoor and Narayanan's case study covers 12 papers that used ML to predict armed conflict. **Four claimed ML beat logistic regression, and none of those four claims could be reproduced.** The papers that looked best were the ones that failed the check. That is the signature of leakage: the improvement is exactly where the methodological error is.

**Chest X-rays.** ChestX-ray14's 112,120 images come from 30,805 patients, and an image-level random split shares patients across train and test. Zech et al. then showed the deeper version: hospital system is decodable from the image itself (99.95%/99.98% accuracy), and prevalence alone reaches AUC 0.861. A model that looks excellent internally can be reading the site. External AUC 0.815 versus internal 0.931 is the size of the illusion.

**COVID-19 imaging.** Roberts et al. (2021) screened 2,212 studies of ML on chest X-rays and CT for COVID-19, included 61 after quality screening, and found **none of the models of potential clinical use** because of methodological flaws and underlying biases. A pandemic's worth of models, and not one of the reviewed models was ready for clinical use.

**Notebooks.** Yang et al. (2022) statically analyzed more than 100,000 public notebooks and found leakage widespread, typically from fitting a transform before splitting or from not splitting at all.

## The single fact

**Leakage is information from the future or from the test set arriving during training; it makes the score optimistic and the model useless in a way no amount of tuning can fix.** Split first, keep entities and time whole, put every learned transform inside the fold, and audit any feature that predicts too well.

## What is still missing

- The full text of Kaufman et al. (paywalled; only the abstract and the OpenAlex record were read).
- A hands-on notebook with a deliberately leaky pipeline, the fix, and the score before and after.
- A real Milvus/embedding duplicate-detection example on the office-notes data.

## Sources

- Kaufman, Rosset, Perlich, Stitelman. "Leakage in data mining: Formulation, detection, and avoidance." *ACM Transactions on Knowledge Discovery from Data* 6(4), 2012. https://doi.org/10.1145/2382577.2382579
- Kapoor, Narayanan. "Leakage and the reproducibility crisis in ML-based science." *Patterns* 4(9):100804, 2023. https://doi.org/10.1016/j.patter.2023.100804 · https://arxiv.org/abs/2207.07048
- "Leakage (machine learning)." Wikipedia. https://en.wikipedia.org/wiki/Leakage_(machine_learning)
- scikit-learn. "Common pitfalls and recommended practices." https://scikit-learn.org/stable/common_pitfalls.html
- scikit-learn. "Cross-validation: evaluating estimator performance." https://scikit-learn.org/stable/modules/cross_validation.html
- scikit-learn. "Permutation feature importance." https://scikit-learn.org/stable/modules/permutation_importance.html
- skfolio. "CombinatorialPurgedCV." https://skfolio.org/generated/skfolio.model_selection.CombinatorialPurgedCV.html
- Zając. "Adversarial validation, part one" and "part two." FastML, 2016. https://fastml.com/adversarial-validation-part-one/ · https://fastml.com/adversarial-validation-part-two/
- Husain. "Debugging AI with adversarial validation." 2024. https://hamel.dev/blog/posts/drift/
- Yang, Brower-Sinning, Lewis, Kästner. "Data Leakage in Notebooks: Static Detection and Better Processes." arXiv:2209.03345, 2022. https://arxiv.org/abs/2209.03345
- Apicella, Isgrò, Prevete. "Don't Push the Button! Exploring Data Leakage Risks in Machine Learning and Transfer Learning." arXiv:2401.13796. https://arxiv.org/abs/2401.13796
- Zech, Badgeley, Liu, Costa, Titano, Oermann. "Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study." *PLoS Medicine* 15(11):e1002683, 2018. https://doi.org/10.1371/journal.pmed.1002683
- Roberts et al. "Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans." *Nature Machine Intelligence* 3:199-217, 2021. https://arxiv.org/abs/2008.06388
- Long reads in this section: `content/book/ch04/03-cross-validation.md`, `content/book/ch04/04-evaluation-metrics.md`

## Next targets

- Item 129: "Classification metrics" (the next topic in Honest Evaluation)
- Then 130 "Regression and ranking metrics", 131 "Choosing metrics and honest uncertainty"
