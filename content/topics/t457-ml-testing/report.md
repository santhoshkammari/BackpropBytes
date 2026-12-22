# 457 — ML testing (MLOps)

**Part:** 12 MLOps
**Section:** Testing, CI/CD & the ML Platform
**Status:** done
**Method:** primary papers and official tool docs, then the practical rules

## What we are looking at

An ML system is code plus data plus a learned model. A test that only checks the code covers a third of it. This topic is the full stack of checks around a model: unit tests of the code and the features, behavioral tests of the model, data validation, slice-based evaluation, and integration tests of the pipeline. Then how to put them in one suite, and what none of them can prove.

## Why ML testing is not software testing

Classic software testing has an oracle: for input `x`, you know the expected output `y`. An ML model has no such oracle for arbitrary inputs. You can write down the answer for ten examples and still not know the answer for the eleventh, and the model's output is a number whose "correctness" is statistical, not boolean.

| | Software | ML |
|---|---|---|
| Artifact | code | code + data + model weights |
| Pass/fail | exact, deterministic | thresholds and distributions |
| Oracle | expected output | often none (properties, directions, slices) |
| Failure mode | crash, wrong output | silent quality drop, valid-looking output |
| Coverage | lines, branches | input space, capabilities, slices |
| Changes without a commit | no | yes: new data arrives every day |

The last two rows are why ML testing is harder. A model can drop from 92% to 74% precision while every HTTP response stays 200. Nothing crashes, so nothing alerts unless you wrote a test that watches quality, not just availability.

## Four layers of tests

The test pyramid still applies, but it gets extra floors. From bottom to top: unit tests of code and features, data tests, behavioral/model tests (including slices), and integration tests.

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="Four stacked layers of ML tests. Bottom, the largest: unit tests of code and feature engineering. Above it: data tests. Above that: behavioral and model tests. Top, the smallest: integration and end-to-end tests.">
<text class="h" x="20" y="24">Many fast tests at the bottom, few slow ones at the top</text>
<rect class="bxa" x="90" y="44" width="300" height="46" rx="6"/>
<text class="h" x="102" y="64">Integration &amp; end-to-end</text>
<text class="s m" x="102" y="82">whole pipeline on a sample, serving parity</text>
<rect class="bx" x="70" y="104" width="340" height="46" rx="6"/>
<text class="h" x="82" y="124">Behavioral &amp; model tests</text>
<text class="s m" x="82" y="142">MFT, INV, DIR, slices, thresholds</text>
<rect class="bx" x="50" y="164" width="380" height="46" rx="6"/>
<text class="h" x="62" y="184">Data tests</text>
<text class="s m" x="62" y="202">schema, ranges, nulls, skew, drift</text>
<rect class="bx" x="30" y="224" width="420" height="46" rx="6"/>
<text class="h" x="42" y="244">Unit tests: code + feature engineering</text>
<text class="s m" x="42" y="262">shapes, dtypes, math on a toy batch, golden values</text>
<text class="s m" x="240" y="296" text-anchor="middle">each layer catches what the one below cannot see</text>
</svg>
<figcaption>The pyramid for ML: hundreds of fast unit tests, a data gate, a smaller set of model behavior tests, and a handful of slow end-to-end runs.</figcaption>
</figure>

Each layer answers a different question. Unit tests: "is the code right on a known input?" Data tests: "is today's data what the pipeline expects?" Behavioral tests: "does the model do the right thing for the right reason?" Integration tests: "do all the pieces still talk to each other?"

## Unit tests

The cheapest tests. No real data, no model, milliseconds each. In ML code the useful ones are:

- **Shapes and dtypes.** A batch goes through the model and comes out with the expected shape, mask shape, and dtype. Most bugs in research code are shape bugs.
- **Loss on a toy batch.** Build logits and labels by hand so the loss is known: perfect predictions give 0 (plus epsilon), swapped labels give a larger value. This catches reductions over the wrong axis, which no shape test sees.
- **Metrics against a hand-computed value.** Accuracy, F1, AUC on a tiny list where you can compute the answer on paper.
- **Preprocessing as a pure function.** Tokenizer round-trip `decode(encode(x)) == x`, normalization idempotent `f(f(x)) == f(x)`, padding and truncation lengths, unknown-token handling.
- **Serialization round-trip.** `predict(load(save(model))) == predict(model)` within tolerance.
- **Determinism.** Same seed, same input, same output.

Two upgrades over example-based tests:

**Property-based testing** (Hypothesis in Python). You state a property, not an example: "sorting is idempotent", "encoding then decoding returns the original string". The framework generates many inputs from a strategy, and when one fails it *shrinks* it to a minimal counterexample. In ML it shines on pure preprocessing code, where the interesting inputs are edge cases you would never type: empty strings, unicode, NaN, huge values.

**Library conformance suites.** `sklearn.utils.estimator_checks.check_estimator` runs a battery of checks that an estimator follows the scikit-learn API contract. `chex` gives assertions and test transformations for JAX (`assert_trees_all_close`, running a test both jitted and not). `torch.testing.assert_close` compares tensors with dtype-aware tolerances. You do not test that softmax sums to 1; you test your code.

```python
from hypothesis import given, strategies as st

@given(st.text())
def test_tokenizer_round_trip(s):
    assert decode(encode(s)) == s          # shrinks to the shortest failing string

@given(st.lists(st.floats(allow_nan=False), min_size=1))
def test_normalize_is_idempotent(xs):
    once = normalize(xs)
    assert normalize(once) == once
```

## Feature engineering tests

A feature is code that runs in two places: the training pipeline (batch, historical data) and the serving path (online, one row at a time). Most feature bugs live in that gap, not in either implementation alone.

What to test:

- **Schema and units.** Column name, dtype, nullable or not, unit (dollars vs cents, seconds vs days), time zone. A feature that silently switches from cents to dollars is a model bug with no exception.
- **Null policy and defaults.** Missing values dropped, filled with what, unknown categories mapped where. Assert it explicitly.
- **Golden dataset.** A small hand-built input with an expected output you computed yourself. Compare with `pandas.testing.assert_frame_equal` (dtype-aware) or a tolerance for floats.
- **Train/serve parity.** Run both implementations on the same raw rows and assert the outputs match. This is the single most valuable feature test.
- **Idempotence and order independence.** Row order must not change the result; re-running must not change it.
- **Point-in-time correctness.** A feature join must only use data that existed at the label's timestamp. Feast implements this as a point-in-time join. Test it structurally: build a case where the latest value differs from the value at label time, and assert the join returns the past one. Otherwise you have leakage that looks like a great model.
- **No target or future leakage.** Stronger than a correlation check: assert that the feature computation only reads tables and timestamps available before the label.

In production, the same check becomes skew detection: compare the distribution of each feature in serving logs with the training distribution (TFDV does this). The test and the monitor are the same assertion at different times.

## Behavioral testing

Behavioral testing treats the model as a black box and probes what it does, not how it was built. CheckList (Ribeiro et al., ACL 2020) is the canonical methodology, borrowed from behavioral testing in software engineering. It defines three test types:

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Three kinds of behavioral test. Minimum functionality: a simple positive sentence must be classified positive. Invariance: changing case or punctuation must not change the prediction. Directional: a negative sentence must score lower than a positive one.">
<text class="h" x="20" y="24">One capability, three kinds of test</text>
<rect class="bxa" x="20" y="40" width="140" height="30" rx="4"/>
<text class="h" x="90" y="60" text-anchor="middle">MFT</text>
<text class="s m" x="90" y="90" text-anchor="middle">Does it work at all?</text>
<text class="s m" x="90" y="108" text-anchor="middle">simple cases, expected label</text>
<rect class="bx" x="20" y="122" width="140" height="44" rx="4"/>
<text class="s mono" x="90" y="140" text-anchor="middle">"I loved it"</text>
<text class="s mono" x="90" y="158" text-anchor="middle">→ positive</text>
<text class="s ok" x="90" y="190" text-anchor="middle">must pass</text>
<text class="s m" x="90" y="212" text-anchor="middle">floor of quality</text>
<rect class="bxa" x="170" y="40" width="140" height="30" rx="4"/>
<text class="h" x="240" y="60" text-anchor="middle">INV</text>
<text class="s m" x="240" y="90" text-anchor="middle">Irrelevant change,</text>
<text class="s m" x="240" y="108" text-anchor="middle">same prediction</text>
<rect class="bx" x="170" y="122" width="140" height="44" rx="4"/>
<text class="s mono" x="240" y="140" text-anchor="middle">"I loved it"</text>
<text class="s mono" x="240" y="158" text-anchor="middle">"i LOVED it!"</text>
<text class="s ok" x="240" y="190" text-anchor="middle">same label</text>
<text class="s m" x="240" y="212" text-anchor="middle">case, names, order</text>
<rect class="bxa" x="320" y="40" width="140" height="30" rx="4"/>
<text class="h" x="390" y="60" text-anchor="middle">DIR</text>
<text class="s m" x="390" y="90" text-anchor="middle">More of X,</text>
<text class="s m" x="390" y="108" text-anchor="middle">more (or less) of Y</text>
<rect class="bx" x="320" y="122" width="140" height="44" rx="4"/>
<text class="s mono" x="390" y="140" text-anchor="middle">"I hated it"</text>
<text class="s mono" x="390" y="158" text-anchor="middle">&lt; "I loved it"</text>
<text class="s ok" x="390" y="190" text-anchor="middle">score goes down</text>
<text class="s m" x="390" y="212" text-anchor="middle">domain knowledge</text>
</svg>
<figcaption>CheckList's three test types: minimum functionality (MFT), invariance (INV), and directional expectation (DIR).</figcaption>
</figure>

- **MFT (minimum functionality test).** Simple, hand-written examples with an obvious expected label. "I loved it" is positive. These are the floor: if an MFT fails, nothing else matters.
- **INV (invariance).** Apply a label-preserving perturbation and the prediction must not change: change case, punctuation, a person's name, add a neutral sentence, reorder rows.
- **DIR (directional expectation).** A perturbation should move the output in a known direction: adding negation to a positive sentence lowers the sentiment; more square feet does not lower the price.

The other half of CheckList is the **capabilities matrix**: rows are capabilities (vocabulary, taxonomy, robustness, fairness, ...), columns are the three test types. It forces you to think across both axes instead of writing a hundred random examples and calling it coverage. The accompanying tool generates cases from templates with placeholders (`{name} loved the movie`) expanded over lists.

The paper's user studies are the argument for doing this: NLP teams with CheckList wrote twice as many tests and found almost three times as many bugs as teams without it, and a commercial sentiment team found new actionable bugs in a model that had already been extensively tested.

## Invariance testing

Invariance is the property `f(x) = f(g(x))` for every transformation `g` that should not change the label.

Good candidates for `g`: synonym substitution, case and punctuation, name and gender swaps in a sentiment sentence, irrelevant numeric fields, row order, batch size, a duplicated example.

Counterfactual invariance (Veitch et al., NeurIPS 2021) is the formal version: changing the irrelevant part of the input must not change the prediction, and this connects to out-of-domain performance. The paper's key caution is that the right way to enforce it depends on the causal structure, in particular whether the label causes the features or the features cause the label. For a practitioner the stress-test form is enough: perturb what should not matter, and measure.

Metamorphic testing is the general framework behind this. When there is no oracle, test a *relation* between outputs of related inputs instead: `search(q)` is a subset of `search(q AND filter)`, `sort(sort(x)) == sort(x)`, `f(x + small noise) ≈ f(x)`. The survey by Chen et al. (ACM Computing Surveys, 2018) catalogs the relations and the open challenges.

Two traps:

1. **A broken model passes invariance trivially.** A classifier that always says "positive" is invariant to everything. Always pair INV with MFT and DIR.
2. **The transformation may not preserve the label.** "I loved it" to "I loved it?" can flip sentiment. Validate the transformation on a gold sample before trusting failures.

Make it statistical: run the perturbation over N examples and assert the fraction of changed predictions is under a threshold, with a confidence interval. One example proves nothing.

```python
def test_name_invariance(model, rows, max_flip=0.02):
    flips = [model(r.text) != model(swap_names(r.text)) for r in rows]
    lo, hi = proportion_ci(sum(flips), len(flips))   # Wilson interval
    assert hi <= max_flip                           # bound the worst plausible rate
```

## Directional expectations

A directional test asserts an order, not a value: if `x'` has more of an attribute than `x`, then `f(x') >= f(x)` (or `<=`). It is the weakest oracle that still catches real bugs, and it captures domain knowledge that accuracy does not.

Examples: sentiment drops when "not" is added; predicted price rises with square footage; risk score rises with debt-to-income; toxicity rises with a slur. Test with pairs that differ in exactly one attribute, and report the fraction of pairs where the direction holds, not a single pair.

Directions can also be enforced at training time. XGBoost's `monotone_constraints` takes one value per feature (`1` increasing, `-1` decreasing, `0` none) and constrains every tree so the prediction respects it. That is not a substitute for the test: the constraint lives on the model input, and the preprocessing in front of it can invert a sign. The test checks the whole pipeline.

Two traps, mirroring invariance:

- **Global non-monotonicity can be legitimate.** Price vs. age of a house goes up then down. Test local directions you are confident about, or the average direction over many pairs.
- **A correlated feature can produce the right direction for the wrong reason.** Counterfactual pairs (one feature changed, everything else fixed) isolate the effect.

```python
def test_negation_lowers_sentiment(model, positives, margin=0.0):
    drops = [model("not " + s) < model(s) - margin for s in positives]
    assert sum(drops) / len(drops) >= 0.9        # not every pair, but most
```

## Data tests

Data tests are unit tests for data: assertions about schema, ranges, nulls, uniqueness, categories, freshness, and distribution. They run before training and before serving, and they fail the pipeline instead of letting bad data reach the model.

**TensorFlow Data Validation (TFDV)** infers a schema from training data and validates new data against it: missing or extra columns, type changes, out-of-domain categories, unexpected values. It also compares distributions: training-serving skew (serving logs vs training data, L-infinity norm for categorical features, Jensen-Shannon divergence for numeric ones) and drift between two spans of data (yesterday vs last week). The output is anomalies, and the pipeline decides whether to block.

**Great Expectations** is the pytest of data. An *Expectation* is one declarative assertion (`expect_column_values_to_be_between`, `expect_column_values_to_not_be_null`). An *Expectation Suite* is the set for a dataset. A *Checkpoint* runs a suite against a batch and stores the result, and *Data Docs* render the results as an HTML report. The vocabulary is large and each expectation is named and documented.

**Deequ** (AWS) does the same at Spark scale: it profiles a dataset and verifies constraints, with the tagline "unit tests for data". Constraints are written in DQDL (Data Quality Definition Language) and include completeness, distinctness, uniqueness, and value ranges.

**Pandera** brings the idea into Python dataframes: a `DataFrameSchema` of `Column`s with `Check`s for pandas, polars, or pyspark, usable inside pytest and integrable with Hypothesis to generate dataframes that satisfy a schema.

**Data contracts** put the test at the boundary between teams: the producer guarantees a schema and semantics, the consumer tests the guarantee. A contract test catches a renamed column before it silently becomes all-null.

```python
import pandera.pandas as pa

schema = pa.DataFrameSchema({
    "user_id": pa.Column(int, unique=True),
    "amount":  pa.Column(float, pa.Check.ge(0)),
    "country": pa.Column(str, pa.Check.isin(["IN", "US", "DE"])),
})

def test_transactions(raw):
    schema.validate(raw)                     # fails with a row-level report
```

What data tests cannot see: wrong labels, biased sampling, a feature that is valid but meaningless. They check the assumptions you wrote down, not the truth. Put them at every stage boundary, since each stage's output is the next one's input, and treat distribution tests as statistics: choose a distance (KS, PSI, JS), a window, and a threshold. Too tight gives alert fatigue; too loose misses drift.

## Slice-based evaluation

An aggregate metric is an average, and averages hide the worst group. A model with 90% overall accuracy can be at 40% on one clinically important subgroup.

**Hidden stratification** (Oakden-Rayner et al., 2020) is the name for this: a dataset label is coarse ("pneumothorax") while the meaningful variation is in an unlabeled subclass ("with chest drain", "without"), and performance differs sharply between them. On medical imaging datasets they measured relative performance differences of over 20% on clinically important subsets.

Where slices come from:

- **Predefined:** demographics, device, geography, tenant, label subclasses, input-length buckets, rare categories, time periods.
- **Discovered:** search the feature-combination lattice for slices that are interpretable, large, and significantly worse than the rest. Slice Finder does exactly this with statistical tests to control false positives. Domino uses cross-modal embeddings plus an error-aware mixture model to find *coherent* slices and describe them in language: it correctly identified 36% of the 1,235 slices in its evaluation framework, a 12 percentage point improvement over prior methods, and generated the exact slice name in 35% of settings.

**Tooling.** TensorFlow Model Analysis (TFMA) computes metrics per slice and applies validation thresholds: a value threshold (metric must be above/below a bound) or a change threshold (relative or absolute change vs. a baseline model). Fairness Indicators computes fairness metrics per group with confidence intervals at multiple thresholds and shows them in a dashboard.

**Mitigation.** Group DRO optimizes the worst-group loss instead of the average. GEORGE (Sohoni et al.) estimates subclass labels by clustering in feature space and applies DRO to those groups, improving worst-case subclass accuracy by up to 22 percentage points without any subclass labels.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="A bar chart of accuracy. The overall bar is 92 percent. Three slice bars are 94, 88 and 61 percent. The 61 percent slice has only 40 examples, so its confidence interval is wide, shown as a range from 46 to 75.">
<text class="h" x="20" y="24">The average hides the worst slice</text>
<text class="s m" x="150" y="58" text-anchor="end">overall</text>
<rect class="bxa" x="160" y="44" width="276" height="20" rx="3"/>
<text class="s mono" x="444" y="59">0.92</text>
<text class="s m" x="150" y="96" text-anchor="end">slice A</text>
<rect class="bxo" x="160" y="82" width="282" height="20" rx="3"/>
<text class="s mono" x="450" y="97">0.94</text>
<text class="s m" x="150" y="134" text-anchor="end">slice B</text>
<rect class="bxo" x="160" y="120" width="264" height="20" rx="3"/>
<text class="s mono" x="432" y="135">0.88</text>
<text class="s m" x="150" y="172" text-anchor="end">slice C</text>
<rect class="bxw" x="160" y="158" width="183" height="20" rx="3"/>
<text class="s mono wa" x="351" y="173">0.61</text>
<path class="lw" d="M298,150 V186"/>
<path class="lw" d="M385,150 V186"/>
<path class="lw" d="M298,168 H385"/>
<text class="s wa" x="342" y="204" text-anchor="middle">95% CI: 0.46 to 0.75</text>
<text class="s m" x="342" y="222" text-anchor="middle">n = 40: small slice, wide interval</text>
<line class="gr" x1="20" y1="240" x2="460" y2="240"/>
<text class="s" x="20" y="262">Slice A and B are large and fine.</text>
<text class="s wa" x="20" y="282">Slice C is a regression test: gate on it and keep it.</text>
</svg>
<figcaption>Every slice is a hypothesis test: report support and confidence intervals, then promote the bad slice into a permanent regression test.</figcaption>
</figure>

Two statistical rules keep slice evaluation honest. First, a minimum support: a slice with 12 examples has a confidence interval so wide it means nothing. Second, multiple comparisons: searching hundreds of slices will find a "significant" bad one by chance, so treat discovery as exploratory and confirm the slice on a fresh sample before acting.

## Integration testing

Integration tests treat the pipeline as the unit: raw data in, prediction out, with the real components wired together. They are few, slow, and catch the failures no unit test can.

- **End-to-end on a small sample.** 100 rows through ingest, features, model, and output. The point is that every interface still fits.
- **Contract tests.** Stage A's output schema equals stage B's input schema. The serving code's expected input matches what the training code produces.
- **Training-serving parity.** Score a batch offline and online with the same rows; predictions must match within tolerance. This is where a different library version or a different default bites.
- **Serialization round-trip.** Save the model, load it in a clean process, compare predictions.
- **Serving tests.** The endpoint starts, returns 200 and the right content type, handles a missing field with the documented error, and meets a latency budget.
- **Data integration.** The point-in-time join runs against the real feature store; the warehouse query returns the expected columns and types.
- **Environment tests.** Pinned dependencies install; the model file is present; CPU and GPU paths agree within tolerance.
- **Shadow deployment.** The last integration test: run the new model on live traffic without acting on its output, and compare with the current model.

Keep them marked (`@pytest.mark.integration`) so the fast suite stays fast, and run them before merge or deploy, not on every keystroke.

## Test suite implementation

The pieces above only pay off if they run at the right time.

**ML Test Score** (Breck et al., IEEE Big Data 2017) is the readiness rubric: 28 binary tests, 7 each in four areas (data, model, infrastructure, monitoring), scored 0 to 28. Examples of what it asks: is there a schema check, are features within expected ranges, is training data reproducible, is model quality measured on held-out data and on slices, is serving latency monitored, are model versions tracked. It is best used as a checklist that shows the gap, not a badge.

**CD4ML** (Continuous Delivery for ML) extends the test pyramid with data and model tests. Its test categories are data tests, component tests, contract tests, model quality tests, and bias/slice tests. The practical version is a schedule:

| When | What runs |
|---|---|
| every commit | unit tests, feature tests (seconds) |
| every PR | data validation on a sample, behavioral tests, model eval on a fixed eval set with thresholds |
| nightly | full data validation, full slice evaluation, end-to-end on the real pipeline |
| pre-deploy | integration, serialization, shadow |

Rules that make the suite survive:

- **Determinism or tolerance.** Fix seeds, pin the data snapshot, compare floats with `rtol/atol`. A flaky test gets deleted, and then it protects nothing.
- **Owned thresholds.** A threshold comes with a confidence interval and an owner, not a number chosen to make the build green.
- **Small and fast.** A 40-minute test that fails one run in five is worse than no test.
- **Every production bug becomes a test.** That is how the suite grows toward the failures that actually happen.
- **Test data is code.** Version the fixtures with the repo; never depend on a mutable live table.

## Testing limitations

- **The oracle problem.** For most model outputs there is no expected value. Tests check properties, directions, and thresholds, not correctness.
- **Tests are finite.** They sample a tiny part of the input space. Passing means "no known bug", not "no bug".
- **Behavioral tests reflect the tester's imagination.** Capabilities you did not think of are not tested. Production errors and slice discovery are how you find the unknown unknown.
- **Data tests validate assumptions, not truth.** They cannot see wrong labels, biased sampling, or a meaningless feature.
- **Slices are statistical.** Small groups have wide intervals, and searching many slices produces false positives.
- **Distribution shift ages every test.** The test set encodes the data you had. Re-evaluate on fresh data or the suite quietly drifts away from the product.
- **Metrics are proxies.** Passing a threshold can be gamed and may not mean the product works.
- **Cost and maintenance.** Full suites are slow and expensive, and tests without owners rot.
- **Non-determinism.** Floating point, GPU kernels, and threads make exact equality meaningless and flaky tests common.
- **Invariance and direction can pass for the wrong reason.** An insensitive model is invariant; a correlated feature can produce the right direction.
- **Fuzzing explores but does not decide.** TensorFuzz uses coverage-guided fuzzing on neural networks to find inputs near the decision boundary and numerical instability; what it finds still needs a human to triage.

The honest summary: a test suite can only prove the absence of the bugs you thought to check. Treat production monitoring as the last test, the one with the real distribution.

## Key takeaways

1. ML testing has four layers: code and feature unit tests, data tests, behavioral/model tests, integration tests. A holdout accuracy number is barely a test.
2. Every test needs an oracle: an expected value, a property (invariance, metamorphic relation), a direction, or a threshold with a confidence interval.
3. Invariance alone is trivially passable; always pair INV with MFT and DIR.
4. Data tests check your assumptions about data, not the data's truth. Labels and sampling need separate audits.
5. Aggregate metrics hide the worst slice. Evaluate slices with support and confidence intervals, then keep the bad ones as regression tests.
6. Fast tests on every commit, expensive tests nightly and before deploy. A flaky test will be deleted, so make tests deterministic or tolerant.
7. Passing means no known bug. Production monitoring is the only test on the real distribution.

## Sources

Papers:
- Breck et al., "The ML test score: a rubric for ML production readiness and technical debt reduction", IEEE Big Data 2017, DOI 10.1109/BigData.2017.8258038.
- Ribeiro et al., "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", ACL 2020, arXiv:2005.04118.
- Zhang et al., "Machine Learning Testing: Survey, Landscapes and Horizons", arXiv:1906.10742 (144 papers on testing properties and components).
- Chen et al., "Metamorphic Testing: A Review of Challenges and Opportunities", ACM Computing Surveys, 2018, DOI 10.1145/3143561.
- Veitch et al., "Counterfactual Invariance to Spurious Correlations: Why and How to Pass Stress Tests", NeurIPS 2021, arXiv:2106.00545.
- Oakden-Rayner et al., "Hidden Stratification Causes Clinically Meaningful Failures in Machine Learning for Medical Imaging", ML4H 2019, arXiv:1909.12475.
- Chung et al., "Automated Data Slicing for Model Validation", arXiv:1807.06068 (Slice Finder).
- Eyuboglu et al., "Domino: Discovering Systematic Errors with Cross-Modal Embeddings", ICLR 2022, arXiv:2203.14960.
- Sagawa et al., "Distributionally Robust Neural Networks for Group Shifts", ICLR 2020, arXiv:1911.08731.
- Sohoni et al., "No Subclass Left Behind: Fine-Grained Robustness in Coarse-Grained Classification Problems", NeurIPS 2020, arXiv:2011.12945.
- Odena et al., "TensorFuzz: Debugging Neural Networks with Coverage-Guided Fuzzing", arXiv:1807.10875.

Tool documentation:
- TFDV: https://www.tensorflow.org/tfx/data_validation/get_started
- Great Expectations: https://docs.greatexpectations.io/docs/core/introduction/gx_overview
- Deequ: https://github.com/awslabs/deequ
- Pandera: https://pandera.readthedocs.io/
- Hypothesis: https://hypothesis.readthedocs.io/
- scikit-learn `check_estimator`: https://scikit-learn.org/stable/modules/generated/sklearn.utils.estimator_checks.check_estimator.html
- Chex: https://chex.readthedocs.io/
- XGBoost monotonic constraints: https://xgboost.readthedocs.io/en/stable/tutorials/monotonic.html
- TFMA: https://www.tensorflow.org/tfx/guide/tfma and https://www.tensorflow.org/tfx/model_analysis/model_validations
- Fairness Indicators: https://www.tensorflow.org/tfx/guide/fairness_indicators
- Feast point-in-time joins: https://docs.feast.dev/getting-started/concepts/point-in-time-joins
- CD4ML: https://martinfowler.com/articles/cd4ml.html
