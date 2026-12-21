# 126 — Splitting the data

**Part:** 04 Classical Machine Learning > Honest Evaluation: Splits, Cross-Validation, Leakage & Metrics > Splitting the data
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Holding data back. Before a model is fit, the rows are divided into parts that never mix: one part to learn from, one to make choices with, one to judge the result. This note covers why the division exists, the three standard parts, and the three ways a plain random split is wrong (stratified, time-based, group-based). Cross-validation, leakage in depth and metrics are the next topics in the lane, and all of them build on this one.

Wikipedia frames the area: "In particular, three data sets are commonly used in different stages of the creation of the model: training, validation, and testing sets." (https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets)

## Why split at all: the sealed envelope

A model scored on the data it was fit on is scoring its memory, not its understanding. Google's crash course says it plainly: "You should test a model against a different set of examples than those used to train the model. ... testing on different examples is stronger proof of your model's fitness than testing on the same set of examples." (https://developers.google.com/machine-learning/crash-course/training-and-test-sets/splitting-data)

The test set is an envelope sealed at the start, opened once at the end. Google's own warning about what happens when it is opened early: "The validation and test sets can 'wear out' with repeated use, requiring fresh data to maintain reliable evaluation results." Every look that changes a decision makes the next score less believable.

The formal reason: the test score estimates generalization error, the loss on data the model has not seen. Wikipedia: "the test data set is a data set used to provide an unbiased evaluation of a model fit on the training data set." (https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets) The training loss is the opposite: it is optimistically biased, because the model was chosen to make it small.

There is a second, subtler reason. A single split is one measurement, and measurements have variance. Arlot and Celisse survey the estimators and their bias/variance behaviour (https://arxiv.org/abs/0907.4728); Bates, Hastie and Tibshirani show that even cross-validation has a more complicated target than most people think (https://arxiv.org/abs/2104.00673). For this topic the lesson is only: one split gives one number with error bars you did not compute, so treat it as evidence, not truth.

## Train, validation, test: three distinct jobs

| set | job | feedback allowed? |
|---|---|---|
| train | fit parameters (weights, coefficients, tree structure) | yes, that is the point |
| validation | choose model, hyperparameters, features, early stopping | yes, many times |
| test | final estimate of generalization error | no, once |

Wikipedia: "A validation data set is a data set of examples used to tune the hyperparameters (i.e. the architecture) of a model." and "The validation data set functions as a hybrid: it is training data used for testing, but neither as part of the low-level training nor as part of the final testing." (https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets)

The jobs differ by which decisions each set is allowed to influence. Validation exists because choosing a model *is* part of learning, and the choice has to be scored on data that was not used to fit the candidates. Test exists because the choice itself overfits validation, so one untouched part must remain. If you tune on the two-way "test" set, it is really a validation set and the final number is optimistic.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One dataset is split into train, validation and test. Train fits the weights, validation chooses settings, test gives the final grade once. A wall keeps test sealed until the end.">
<defs><marker id="p126ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One dataset, three jobs</text>
<rect class="bxa" x="20" y="40" width="276" height="36"/>
<text x="158" y="63" text-anchor="middle">train</text>
<rect class="bx" x="296" y="40" width="92" height="36"/>
<text x="342" y="63" text-anchor="middle">validation</text>
<rect class="bxw" x="388" y="40" width="72" height="36"/>
<text x="424" y="63" text-anchor="middle">test</text>
<text class="s m" x="158" y="96" text-anchor="middle">fit the weights</text>
<text class="s m" x="342" y="94" text-anchor="middle">choose</text>
<text class="s m" x="342" y="110" text-anchor="middle">settings</text>
<text class="s m" x="424" y="94" text-anchor="middle">final</text>
<text class="s m" x="424" y="110" text-anchor="middle">grade</text>
<path class="la" d="M342,118 V138 H158 V108" marker-end="url(#p126ra)"/>
<text class="s ac" x="250" y="154" text-anchor="middle">every choice flows back</text>
<path class="lw dash" d="M382,30 V170"/>
<text class="s wa" x="424" y="134" text-anchor="middle">sealed</text>
<text class="s wa" x="424" y="150" text-anchor="middle">until the end</text>
<text class="s m" x="20" y="194">More looks at validation: its score drifts up.</text>
<text class="s m" x="20" y="214">Test is opened once, and you report that number.</text>
<text class="s ok" x="20" y="238">Split first, then fit anything on train only.</text>
</svg>
<figcaption>Train fits, validation chooses, test judges once: the test set stays sealed so its score stays honest.</figcaption>
</figure>

### Test-set peeking

Peeking is using the test score to choose among models, features or settings. The winner's reported score is then the maximum of many noisy estimates, and a maximum is biased upward. This is "over-fitting in model selection". Cawley and Talbot (JMLR 2010) demonstrate that "a low variance is at least as important" as unbiasedness, because a noisy selection criterion lets a model win by luck, and the effect "is often of comparable magnitude to differences in performance between learning algorithms". (https://jmlr.org/papers/v11/cawley10a.html)

Varma and Simon (BMC Bioinformatics 2006) measured the size of the problem on microarray data: "using CV to compute an error estimate for a classifier that has itself been tuned using CV gives a significantly biased estimate of the true error" and "A nested CV procedure provides an almost unbiased estimate of the true error." (https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/)

Bates, Hastie and Tibshirani add a second wrinkle: cross-validation "estimates the average prediction error of models fit on other unseen training sets drawn from the same population", not the error of the model you actually fit; and "the usual estimate of variance is too small", so they use a nested scheme to estimate the variance of the CV estimate itself. (https://arxiv.org/abs/2104.00673)

The practical rule: keep the test set sealed, tune with CV (or a validation set) inside the rest, open test once. If many models must be compared, compare them on validation or CV, never on test.

## Random splitting

The default: shuffle the rows, cut a fraction. scikit-learn's signature is

```
train_test_split(*arrays, test_size=None, train_size=None,
                 random_state=None, shuffle=True, stratify=None)
```

with these documented defaults (https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html):
- `test_size=None`: "If train_size is also None, it will be set to 0.25."
- `shuffle=True`: rows are shuffled before the cut.
- `random_state=None`: no reproducibility unless you pass a seed.
- `stratify=None`: plain random split unless you pass labels.

Random is right when rows are exchangeable: independent, no time order, no repeated entity, enough data that every part is representative. It is wrong in three common cases, each covered below: time order, grouped rows, and duplicates (the same row, or the same entity, appearing on both sides).

Duplicates deserve their own line. Google: after splitting, "delete any examples in the validation set or test set that are duplicates of examples in the training set. The only fair test of a model is against new examples, not duplicates." And a good test set is "statistically significant, representative of the dataset and real-world data, and contains no duplicates from the training set." (https://developers.google.com/machine-learning/crash-course/training-and-test-sets/splitting-data)

`random_state` is not a statistical choice; it makes an experiment reproducible. But choosing the seed that gives the best test score is peeking in disguise: it is another decision made by looking at test.

## Stratified splits

Stratifying keeps each class's share in every part. `train_test_split(..., stratify=y)`: "If not None, data is split in a stratified fashion, using this as the class labels." For cross-validation, "StratifiedKFold is a variation of K-fold which returns stratified folds: each set contains approximately the same percentage of samples of each target class as the complete set." (https://scikit-learn.org/stable/modules/cross_validation.html)

Why it matters: with a rare class, a plain random split can put zero positives in the validation part. Then the validation score says nothing about the rare class, or is undefined for metrics like recall, and the fold-to-fold variance is huge. Stratifying bounds that: every part can see every class.

When to use it: classification, especially with imbalance or small n. It changes nothing about independence; it only fixes the composition of each part.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Twenty rows with four rare rows. A random split puts three rare rows in train, zero in validation and one in test. A stratified split puts two, one and one, so every part keeps the class share.">
<text class="h" x="20" y="22">Random split</text>
<rect class="bx" x="20" y="32" width="20" height="20"/>
<rect class="bxw" x="40" y="32" width="20" height="20"/>
<rect class="bx" x="60" y="32" width="20" height="20"/>
<rect class="bx" x="80" y="32" width="20" height="20"/>
<rect class="bx" x="100" y="32" width="20" height="20"/>
<rect class="bxw" x="120" y="32" width="20" height="20"/>
<rect class="bx" x="140" y="32" width="20" height="20"/>
<rect class="bx" x="160" y="32" width="20" height="20"/>
<rect class="bx" x="180" y="32" width="20" height="20"/>
<rect class="bxw" x="200" y="32" width="20" height="20"/>
<rect class="bx" x="220" y="32" width="20" height="20"/>
<rect class="bx" x="240" y="32" width="20" height="20"/>
<rect class="bx" x="260" y="32" width="20" height="20"/>
<rect class="bx" x="280" y="32" width="20" height="20"/>
<rect class="bx" x="300" y="32" width="20" height="20"/>
<rect class="bx" x="320" y="32" width="20" height="20"/>
<rect class="bx" x="340" y="32" width="20" height="20"/>
<rect class="bxw" x="360" y="32" width="20" height="20"/>
<rect class="bx" x="380" y="32" width="20" height="20"/>
<rect class="bx" x="400" y="32" width="20" height="20"/>
<text class="s wa" x="50" y="47" text-anchor="middle">R</text>
<text class="s wa" x="130" y="47" text-anchor="middle">R</text>
<text class="s wa" x="210" y="47" text-anchor="middle">R</text>
<text class="s wa" x="370" y="47" text-anchor="middle">R</text>
<path class="gr dash" d="M260,32 V52 M340,32 V52"/>
<text class="s m" x="140" y="70" text-anchor="middle">train 12</text>
<text class="s m" x="300" y="70" text-anchor="middle">val 4</text>
<text class="s m" x="380" y="70" text-anchor="middle">test 4</text>
<text class="s ok" x="140" y="90" text-anchor="middle">3 rare</text>
<text class="s wa" x="300" y="90" text-anchor="middle">0 rare</text>
<text class="s" x="380" y="90" text-anchor="middle">1 rare</text>
<text class="h" x="20" y="130">Stratified split (stratify=y)</text>
<rect class="bx" x="20" y="140" width="20" height="20"/>
<rect class="bxw" x="40" y="140" width="20" height="20"/>
<rect class="bx" x="60" y="140" width="20" height="20"/>
<rect class="bx" x="80" y="140" width="20" height="20"/>
<rect class="bx" x="100" y="140" width="20" height="20"/>
<rect class="bxw" x="120" y="140" width="20" height="20"/>
<rect class="bx" x="140" y="140" width="20" height="20"/>
<rect class="bx" x="160" y="140" width="20" height="20"/>
<rect class="bx" x="180" y="140" width="20" height="20"/>
<rect class="bx" x="200" y="140" width="20" height="20"/>
<rect class="bx" x="220" y="140" width="20" height="20"/>
<rect class="bx" x="240" y="140" width="20" height="20"/>
<rect class="bxw" x="260" y="140" width="20" height="20"/>
<rect class="bx" x="280" y="140" width="20" height="20"/>
<rect class="bx" x="300" y="140" width="20" height="20"/>
<rect class="bx" x="320" y="140" width="20" height="20"/>
<rect class="bx" x="340" y="140" width="20" height="20"/>
<rect class="bxw" x="360" y="140" width="20" height="20"/>
<rect class="bx" x="380" y="140" width="20" height="20"/>
<rect class="bx" x="400" y="140" width="20" height="20"/>
<text class="s wa" x="50" y="155" text-anchor="middle">R</text>
<text class="s wa" x="130" y="155" text-anchor="middle">R</text>
<text class="s wa" x="270" y="155" text-anchor="middle">R</text>
<text class="s wa" x="370" y="155" text-anchor="middle">R</text>
<path class="gr dash" d="M260,140 V160 M340,140 V160"/>
<text class="s m" x="140" y="178" text-anchor="middle">train 12</text>
<text class="s m" x="300" y="178" text-anchor="middle">val 4</text>
<text class="s m" x="380" y="178" text-anchor="middle">test 4</text>
<text class="s" x="140" y="198" text-anchor="middle">2 rare</text>
<text class="s" x="300" y="198" text-anchor="middle">1 rare</text>
<text class="s" x="380" y="198" text-anchor="middle">1 rare</text>
<text class="s m" x="20" y="238">Same 20 rows and the same 4 rare rows.</text>
<text class="s m" x="20" y="258">Only where each row lands changes.</text>
<text class="s" x="20" y="286">Stratify keeps each class's share in every part.</text>
</svg>
<figcaption>Same data, two shuffles: stratification stops a rare class from vanishing out of a small validation part.</figcaption>
</figure>

## Time-based splits

Never let the model train on the future of the thing it is predicting. Google's Rule #33: "If you produce a model based on the data until January 5th, test the model on the data from January 6th and after. In general, measure performance of a model on the data gathered after the data you trained the model on, as this better reflects what your system will do in production." (https://developers.google.com/machine-learning/guides/rules-of-ml)

scikit-learn's `TimeSeriesSplit`: "Provides train/test indices to split time-ordered data, where other cross-validation methods are inappropriate, as they would lead to training on future data and evaluating on past data." Its defaults are `n_splits=5`, `max_train_size=None`, `test_size=None` (which becomes `n_samples // (n_splits + 1)`), `gap=0`. And "unlike standard cross-validation methods, successive training sets are supersets of those that come before them." (https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)

The CV guide spells out the failure of shuffling: methods like `KFold` and `ShuffleSplit` "assume the samples are independent and identically distributed, and would result in unreasonable correlation between training and testing instances (yielding poor estimates of generalization error) on time series data." (https://scikit-learn.org/stable/modules/cross_validation.html)

Hyndman and Athanasopoulos define the rolling version: "there are a series of test sets, each consisting of a single observation. The corresponding training set consists only of observations that occurred prior to the observation that forms the test set. Thus, no future observations can be used in constructing the forecast. Since it is not possible to obtain a reliable forecast based on a small training set, the earliest observations are not considered as test sets." (https://otexts.com/fpp3/tscv.html)

Two shapes of the same rule:
- **Cutoff holdout**: train before date d, test after. One shot, simple, good for a final number.
- **Rolling origin / walk-forward**: train on everything before t, test on the next block, move t forward. `TimeSeriesSplit` expands the train window by default; `max_train_size` makes it a fixed rolling window.

The `gap` parameter exists because the boundary is not always clean: if the label looks 7 days ahead, rows just before the cutoff carry information about the test period, and dropping a gap of that many samples restores honesty. Same reasoning for lagged features.

Stationarity caveat, from Cerqueira, Torgo and Mozetic (2019), who compared estimation methods on 62 real time series: "cross-validation approaches can be applied to stationary time series. However, in real-world scenarios, when different sources of non-stationary variation are at play, the most accurate estimates are produced by out-of-sample methods that preserve the temporal order of observations." (https://arxiv.org/abs/1905.11744) Hyndman adds that ordinary k-fold is sometimes not valid for time series, yet it does work for autoregressions with lagged predictors, citing Bergmeir, Hyndman and Koo (2015). (https://robjhyndman.com/hyndsight/tscv/)

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Twelve months in order. A random split puts test months between train months. A cutoff split trains on months one to eight and tests on nine to twelve. Four rolling-origin folds each train on all earlier months and test on the next two.">
<text class="h" x="20" y="20">12 months, in order</text>
<rect class="bx" x="96" y="36" width="30" height="22"/>
<rect class="bx" x="126" y="36" width="30" height="22"/>
<rect class="bxa" x="156" y="36" width="30" height="22"/>
<rect class="bx" x="186" y="36" width="30" height="22"/>
<rect class="bx" x="216" y="36" width="30" height="22"/>
<rect class="bx" x="246" y="36" width="30" height="22"/>
<rect class="bxa" x="276" y="36" width="30" height="22"/>
<rect class="bx" x="306" y="36" width="30" height="22"/>
<rect class="bx" x="336" y="36" width="30" height="22"/>
<rect class="bx" x="366" y="36" width="30" height="22"/>
<rect class="bxa" x="396" y="36" width="30" height="22"/>
<rect class="bx" x="426" y="36" width="30" height="22"/>
<text class="s m" x="86" y="51" text-anchor="end">random</text>
<text class="s m" x="20" y="76">test months sit inside the train span</text>
<rect class="bx" x="96" y="92" width="30" height="22"/>
<rect class="bx" x="126" y="92" width="30" height="22"/>
<rect class="bx" x="156" y="92" width="30" height="22"/>
<rect class="bx" x="186" y="92" width="30" height="22"/>
<rect class="bx" x="216" y="92" width="30" height="22"/>
<rect class="bx" x="246" y="92" width="30" height="22"/>
<rect class="bx" x="276" y="92" width="30" height="22"/>
<rect class="bx" x="306" y="92" width="30" height="22"/>
<rect class="bxa" x="336" y="92" width="30" height="22"/>
<rect class="bxa" x="366" y="92" width="30" height="22"/>
<rect class="bxa" x="396" y="92" width="30" height="22"/>
<rect class="bxa" x="426" y="92" width="30" height="22"/>
<text class="s m" x="86" y="107" text-anchor="end">cutoff</text>
<text class="s m" x="20" y="132">train past, test future: honest, one shot</text>
<rect class="bx" x="96" y="158" width="30" height="20"/>
<rect class="bx" x="126" y="158" width="30" height="20"/>
<rect class="bx" x="156" y="158" width="30" height="20"/>
<rect class="bx" x="186" y="158" width="30" height="20"/>
<rect class="bxa" x="216" y="158" width="30" height="20"/>
<rect class="bxa" x="246" y="158" width="30" height="20"/>
<rect class="bx dash" x="276" y="158" width="30" height="20"/>
<rect class="bx dash" x="306" y="158" width="30" height="20"/>
<rect class="bx dash" x="336" y="158" width="30" height="20"/>
<rect class="bx dash" x="366" y="158" width="30" height="20"/>
<rect class="bx dash" x="396" y="158" width="30" height="20"/>
<rect class="bx dash" x="426" y="158" width="30" height="20"/>
<text class="s m" x="86" y="172" text-anchor="end">fold 1</text>
<rect class="bx" x="96" y="186" width="30" height="20"/>
<rect class="bx" x="126" y="186" width="30" height="20"/>
<rect class="bx" x="156" y="186" width="30" height="20"/>
<rect class="bx" x="186" y="186" width="30" height="20"/>
<rect class="bx" x="216" y="186" width="30" height="20"/>
<rect class="bx" x="246" y="186" width="30" height="20"/>
<rect class="bxa" x="276" y="186" width="30" height="20"/>
<rect class="bxa" x="306" y="186" width="30" height="20"/>
<rect class="bx dash" x="336" y="186" width="30" height="20"/>
<rect class="bx dash" x="366" y="186" width="30" height="20"/>
<rect class="bx dash" x="396" y="186" width="30" height="20"/>
<rect class="bx dash" x="426" y="186" width="30" height="20"/>
<text class="s m" x="86" y="200" text-anchor="end">fold 2</text>
<rect class="bx" x="96" y="214" width="30" height="20"/>
<rect class="bx" x="126" y="214" width="30" height="20"/>
<rect class="bx" x="156" y="214" width="30" height="20"/>
<rect class="bx" x="186" y="214" width="30" height="20"/>
<rect class="bx" x="216" y="214" width="30" height="20"/>
<rect class="bx" x="246" y="214" width="30" height="20"/>
<rect class="bx" x="276" y="214" width="30" height="20"/>
<rect class="bx" x="306" y="214" width="30" height="20"/>
<rect class="bxa" x="336" y="214" width="30" height="20"/>
<rect class="bxa" x="366" y="214" width="30" height="20"/>
<rect class="bx dash" x="396" y="214" width="30" height="20"/>
<rect class="bx dash" x="426" y="214" width="30" height="20"/>
<text class="s m" x="86" y="228" text-anchor="end">fold 3</text>
<rect class="bx" x="96" y="242" width="30" height="20"/>
<rect class="bx" x="126" y="242" width="30" height="20"/>
<rect class="bx" x="156" y="242" width="30" height="20"/>
<rect class="bx" x="186" y="242" width="30" height="20"/>
<rect class="bx" x="216" y="242" width="30" height="20"/>
<rect class="bx" x="246" y="242" width="30" height="20"/>
<rect class="bx" x="276" y="242" width="30" height="20"/>
<rect class="bx" x="306" y="242" width="30" height="20"/>
<rect class="bx" x="336" y="242" width="30" height="20"/>
<rect class="bx" x="366" y="242" width="30" height="20"/>
<rect class="bxa" x="396" y="242" width="30" height="20"/>
<rect class="bxa" x="426" y="242" width="30" height="20"/>
<text class="s m" x="86" y="256" text-anchor="end">fold 4</text>
<text class="s m" x="20" y="288">rolling origin: train grows, test is always after</text>
<text class="s ok" x="20" y="308">TimeSeriesSplit does exactly this</text>
</svg>
<figcaption>Shuffling a time series lets the model learn from the future; a cutoff or a rolling origin always tests on later months.</figcaption>
</figure>

## Group-based splits

Rows are not always independent. One patient gives many records, one user many sessions, one document many chunks. A random split puts some records of the same entity in train and some in test, and a flexible model can memorize the entity: the test score then measures memory, not generalization.

scikit-learn `GroupKFold`: "K-fold iterator variant with non-overlapping groups. Each group will appear exactly once in the test set across all folds (the number of distinct groups has to be at least equal to the number of folds)." (https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)

The CV guide explains why: "GroupKFold is a variation of K-fold which ensures that the same group is not represented in both testing and training sets. For example if the data is obtained from different subjects with several samples per-subject and if the model is flexible enough to learn from highly person specific features it could fail to generalize to new subjects." (https://scikit-learn.org/stable/modules/cross_validation.html)

Use `GroupShuffleSplit` for a single holdout and `GroupKFold` for CV. The hard part is usually noticing the group: ask what entity the rows repeat within, and whether the model is allowed to know it. If a group id exists, pass `groups=`; if not, derive it (patient id, session id, source document).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Nine rows from three patients. In a random split each patient appears in both train and test. Grouping keeps each patient entirely on one side, so patient B is the whole test set.">
<text class="h" x="20" y="22">Random rows</text>
<rect class="bx" x="20" y="34" width="40" height="28"/>
<rect class="bx" x="60" y="34" width="40" height="28"/>
<rect class="bxa" x="100" y="34" width="40" height="28"/>
<rect class="bx" x="140" y="34" width="40" height="28"/>
<rect class="bxa" x="180" y="34" width="40" height="28"/>
<rect class="bx" x="220" y="34" width="40" height="28"/>
<rect class="bx" x="260" y="34" width="40" height="28"/>
<rect class="bx" x="300" y="34" width="40" height="28"/>
<rect class="bxa" x="340" y="34" width="40" height="28"/>
<text x="40" y="53" text-anchor="middle">A</text>
<text x="80" y="53" text-anchor="middle">A</text>
<text x="120" y="53" text-anchor="middle">B</text>
<text x="160" y="53" text-anchor="middle">C</text>
<text x="200" y="53" text-anchor="middle">A</text>
<text x="240" y="53" text-anchor="middle">B</text>
<text x="280" y="53" text-anchor="middle">C</text>
<text x="320" y="53" text-anchor="middle">B</text>
<text x="360" y="53" text-anchor="middle">C</text>
<text class="s m" x="20" y="84">A, B and C are each on both sides</text>
<text class="h" x="20" y="116">Grouped by patient</text>
<rect class="bx" x="20" y="128" width="40" height="28"/>
<rect class="bx" x="60" y="128" width="40" height="28"/>
<rect class="bx" x="100" y="128" width="40" height="28"/>
<rect class="bxa" x="140" y="128" width="40" height="28"/>
<rect class="bxa" x="180" y="128" width="40" height="28"/>
<rect class="bxa" x="220" y="128" width="40" height="28"/>
<rect class="bx" x="260" y="128" width="40" height="28"/>
<rect class="bx" x="300" y="128" width="40" height="28"/>
<rect class="bx" x="340" y="128" width="40" height="28"/>
<text x="40" y="147" text-anchor="middle">A</text>
<text x="80" y="147" text-anchor="middle">A</text>
<text x="120" y="147" text-anchor="middle">A</text>
<text x="160" y="147" text-anchor="middle">B</text>
<text x="200" y="147" text-anchor="middle">B</text>
<text x="240" y="147" text-anchor="middle">B</text>
<text x="280" y="147" text-anchor="middle">C</text>
<text x="320" y="147" text-anchor="middle">C</text>
<text x="360" y="147" text-anchor="middle">C</text>
<text class="s m" x="20" y="178">patient B is the whole test set</text>
<rect class="bx" x="20" y="196" width="24" height="18"/>
<text class="s" x="52" y="210">train</text>
<rect class="bxa" x="130" y="196" width="24" height="18"/>
<text class="s" x="162" y="210">test</text>
<text class="s m" x="20" y="238">GroupKFold: each group appears once in test.</text>
</svg>
<figcaption>Random rows leak the patient into both sides; grouping makes the test a set of unseen patients.</figcaption>
</figure>

## Leakage: the failure that splits exist to prevent

Definition from the scikit-learn pitfalls page: "Data leakage occurs when information that would not be available at prediction time is used when building the model. This results in overly optimistic performance estimates, for example from cross-validation, and thus poorer performance when the model is used on actually novel data." (https://scikit-learn.org/stable/common_pitfalls.html)

Wikipedia: leakage "refers to the use of information during model training that would not be available at prediction time." (https://en.wikipedia.org/wiki/Leakage_(machine_learning))

The canonical order-of-operations bug: scale or select features on all rows, then split. The test rows' statistics are now inside the training pipeline. scikit-learn's docs show it on random data: the leaky version scores 0.76 accuracy on the test set, and after splitting first the score is "close to chance".

Verified locally (`mainenv`, scikit-learn 1.8): 200 rows, 2000 pure-noise features, base rate 0.49. Selecting 25 features on all rows and running 5-fold CV gives **0.73**; selecting inside each fold gives **0.495**, i.e. chance. A single holdout showed the same pattern (0.72 leaky) but the honest holdout read 0.34, not 0.50: one small test set (50 rows) is itself a noisy measurement. That is the first section's point in numbers.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Top: the selector is fit on all rows, train and test, and the test score is 0.73. Bottom: the selector is fit on the train rows only, and the test score is 0.50, chance.">
<text class="h" x="20" y="22">Fit first, split later</text>
<rect class="bx" x="20" y="32" width="300" height="28"/>
<text class="s" x="170" y="51" text-anchor="middle">train</text>
<rect class="bxa" x="320" y="32" width="140" height="28"/>
<text class="s" x="390" y="51" text-anchor="middle">test</text>
<path class="lw" d="M20,68 V78 H460 V68"/>
<text class="s wa" x="240" y="96" text-anchor="middle">selector fit on all rows, test included</text>
<text class="s wa" x="240" y="118" text-anchor="middle">test score 0.73 on pure noise</text>
<text class="h" x="20" y="152">Split first, fit later</text>
<rect class="bx" x="20" y="162" width="300" height="28"/>
<text class="s" x="170" y="181" text-anchor="middle">train</text>
<rect class="bxa" x="320" y="162" width="140" height="28"/>
<text class="s" x="390" y="181" text-anchor="middle">test</text>
<path class="lo" d="M20,198 V208 H320 V198"/>
<text class="s ok" x="170" y="226" text-anchor="middle">selector fit on train only</text>
<text class="s ok" x="240" y="250" text-anchor="middle">test score 0.50 = chance</text>
</svg>
<figcaption>Same data, same model: only the selector's view changed. The leaky score looks like skill; the honest one is chance.</figcaption>
</figure>

Moscovich and Rosset (2019) show it is not only supervised steps: "unsupervised preprocessing can, in fact, introduce a substantial bias into cross-validation estimates", for variance-based feature selection, rare-category grouping and rescaling done before CV. (https://arxiv.org/abs/1901.08974)

At field scale, Kapoor and Narayanan surveyed the scientific literature and found "17 fields where errors have been found, collectively affecting 329 papers and in some cases leading to wildly overoptimistic conclusions", with "a fine-grained taxonomy of 8 types of leakage". (https://arxiv.org/abs/2207.07048)

The fix is order and scope, not vigilance:
1. Split first.
2. `fit` / `fit_transform` on train only.
3. `transform` on validation and test.
4. Put every step in a `Pipeline`, so CV repeats the whole chain per fold.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

model = make_pipeline(StandardScaler(), SelectKBest(k=25), LogisticRegression())
scores = cross_val_score(model, X, y, cv=5)   # every step refit inside each fold
```

## Split strategy selection

A decision list, in order:

1. **Time column, prediction into the future?** Time-based split: cutoff holdout for one number, rolling origin for CV, with a gap matching the label horizon.
2. **Rows repeat within entities?** Group split: `GroupShuffleSplit` for a holdout, `GroupKFold` for CV.
3. **Classification with imbalance or small n?** Stratified split or `StratifiedKFold`.
4. **None of the above?** Random split.

Then the layering: choose models and hyperparameters with CV on train+validation, keep test for one final number, and use nested CV when the reported number must belong to a tuned model.

Sizes: the test set must be large enough to be statistically significant (Google's criterion), which for a rare event means enough *positives*, not just enough rows. 80/20 is a habit, not a law: a million rows can spare 1% for test, while 200 rows cannot spare 20% easily. The split should also mirror how the model will be used: new patients, future months or new documents, not just new rows.

## Relationship to the lane

This is the first topic of "Splitting the data" (8) under "Honest Evaluation" (50) in part 04. The lane then goes to Cross-validation (127), Data leakage (128) and the metrics topics (129-131). Splitting is the base case of cross-validation (one split versus k), leakage is what a badly drawn split causes, and a metric is only as meaningful as the split it is read on.

Nearby long reads in this repo: `content/book/ch03/03-feature-selection-data-splitting.md` (splitting plus feature selection), `content/book/ch04/03-cross-validation.md` and `content/book/ch04/04-evaluation-metrics.md`.

## The single fact

**A split is a promise about the future: fit on one part, choose on a second, judge once on a third that the model has never seen. Every rule of honest evaluation is that promise kept: shuffle only when rows are exchangeable, stratify when classes are rare, cut on time and keep groups whole when rows are dependent, and let nothing from the test part touch any fit. The moment the test score influences a choice, the test has become validation and the promise is broken.**

## What is still missing

- Cross-validation mechanics (k, leave-one-out, repeated, nested) is the next topic.
- Metrics: which number to read (accuracy vs precision/recall/F1 vs AUC vs calibration) comes later in the lane.
- I verified the preprocessing leak locally (0.73 vs 0.50) but did not run the group or time splitters on a dataset; those are argued from the sources.
- Stratification for regression targets and for multilabel problems is not worked here.

## Next targets

- Topic 127, Cross-validation, then 128, Data leakage, then the metrics topics 129-131.
