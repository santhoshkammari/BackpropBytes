# Part 04 capstone: who should the bank call?

**Part:** 04 Classical Machine Learning

**Time:** 8 to 12 hours · **Prerequisites:** the workflow, leakage, metrics, pipelines and model-selection sections of Part 04 · **Stack:** Python, pandas, scikit-learn

## Why this capstone

Part 04 has 53 topics. This capstone is the 54th: one realistic job that needs the workflow, the leakage discipline, the metrics, the preprocessing pipeline, the model zoo, the tuning and the unsupervised view, in the order a real project uses them. The dataset is small enough to run on a laptop and awkward enough to punish every shortcut.

## The brief

You are the data scientist on the CRM team of a retail bank. The bank sells term deposits by phone. Each campaign wave, the call centre can place about 1,800 calls, and the list of customers to consider is about 9,000. A call costs money and most calls do not convert.

The marketing manager asks one question:

> We can call 1,800 people this week. Which ones do we call first?

That is a ranking and cut-off problem, not a yes/no classifier. You deliver:

- a score per customer and a ranked list,
- a cut-off with a reason,
- the expected value of the wave at that cut-off,
- the uncertainty around your numbers.

Finance gives you two constants: a converted term deposit is worth about €100 in margin, and one call costs about €5. You may disagree with these numbers, but then rerun the analysis with yours: the decision rule is the point, not the constants.

Three constraints make it real:

1. At scoring time you only know what the bank knows **before** the call.
2. The campaign runs for months, so the customers you score are **later in time** than the ones you trained on.
3. The manager reads **one page**.

## The dataset

UCI Machine Learning Repository, Bank Marketing: https://archive.ics.uci.edu/dataset/222/bank+marketing

Download `bank+marketing.zip` and unzip it twice: the outer archive holds `bank.zip`, which holds `bank-full.csv`. Read it with `pd.read_csv("bank-full.csv", sep=";")`.

45,211 rows, 16 inputs and one target:

| Group | Columns | Known |
|---|---|---|
| Client profile | `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan` | before the call |
| This campaign | `contact`, `day`, `month`, `campaign` | before the call |
| Earlier campaigns | `pdays`, `previous`, `poutcome` | before the call |
| This call | `duration` | **after** the call: leak |
| Target | `y` | after the call |

Facts to know before you model:

- **Class imbalance:** 5,289 of 45,211 rows are `yes` (11.7%).
- **Clean but not simple:** no missing cells and no duplicate rows, yet `job`, `education`, `contact` and `poutcome` carry literal `"unknown"` strings. That is missingness in disguise.
- **`pdays = -1`** means "never contacted before" and covers 81.7% of rows. Treated as a number it says "contacted 1 day ago", which is backwards. 18.3% of customers had an earlier contact, and `poutcome` only means something for them.
- **`duration`** is the call length in seconds: 180 s median overall, 426 s for subscribers, 164 s for non-subscribers. You learn it after the call, together with its outcome. UCI's own note says to discard it for a realistic model. The reference measures what keeping it does: ROC-AUC 0.535 goes to 0.912.
- **Rows are in date order**, May 2008 to Nov 2010, and the positive rate is not stable. In ten equal blocks of rows it runs 3.0, 3.7, 4.8, 6.4, 6.1, 6.2, 10.5, 13.1, 16.1 and 47.1%. The campaign, the economy and the customer mix all change. A random split trains on 2010 and tests on 2008.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Positive rate by tenth of the rows: 3 percent at the start, 47 percent at the end, with train, validation and test spans marked.">
<line class="gr" x1="30" y1="180" x2="470" y2="180"/>
<rect class="fa" x="46" y="172" width="30" height="8"/>
<rect class="fa" x="88" y="170" width="30" height="10"/>
<rect class="fa" x="130" y="167" width="30" height="13"/>
<rect class="fa" x="172" y="162" width="30" height="18"/>
<rect class="fa" x="214" y="163" width="30" height="17"/>
<rect class="fa" x="256" y="163" width="30" height="17"/>
<rect class="fa" x="298" y="151" width="30" height="29"/>
<rect class="fa" x="340" y="144" width="30" height="36"/>
<rect class="fa" x="382" y="136" width="30" height="44"/>
<rect class="fw" x="424" y="50" width="30" height="130"/>
<text class="s" x="61" y="164" text-anchor="middle">3%</text>
<text class="s" x="439" y="42" text-anchor="middle">47%</text>
<line class="ln dash" x1="292" y1="30" x2="292" y2="180"/>
<line class="ln dash" x1="376" y1="30" x2="376" y2="180"/>
<text class="s m" x="166" y="198" text-anchor="middle">train (60%)</text>
<text class="s m" x="334" y="198" text-anchor="middle">val</text>
<text class="s m" x="420" y="198" text-anchor="middle">test</text>
<text class="s m" x="30" y="222">rows are in date order, May 2008 to Nov 2010</text>
</svg>
<figcaption>Ten equal blocks of rows in file order. The positive rate goes from 3% to 47%, so the last rows are nothing like the first.</figcaption>
</figure>

Citation: S. Moro, P. Cortez and P. Rita, *A data-driven approach to predict the success of bank telemarketing*, Decision Support Systems 62 (2014) 22-31. DOI 10.24432/C5K306, license CC BY 4.0.

## What you hand in

1. `report.md` or a notebook, with every number in it reproducible.
2. `run.py`: one command that rebuilds every table from the raw CSV.
3. `memo.md`: one page for the marketing manager.
4. Optional but recommended: a few asserts, that the split is chronological, that `duration` is absent from `X`, and that the pipeline is fitted on train only.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Data flow: CSV, chronological split, a column transformer with numeric, categorical and binary branches, then logistic regression and a ranked list.">
<defs><marker id="p04c4ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="90" y="10" width="300" height="40" rx="6"/>
<text class="h" x="240" y="35" text-anchor="middle">bank-full.csv (45,211 × 17)</text>
<path class="ln" d="M240,50 V66" marker-end="url(#p04c4ah)"/>
<rect class="bx" x="90" y="70" width="300" height="40" rx="6"/>
<text class="h" x="240" y="95" text-anchor="middle">chronological split 60 / 20 / 20</text>
<path class="ln" d="M240,110 V126" marker-end="url(#p04c4ah)"/>
<rect class="gr dash" x="20" y="130" width="440" height="100" rx="8"/>
<text class="s m" x="32" y="148">ColumnTransformer, fitted on train only</text>
<rect class="bx" x="32" y="158" width="136" height="56" rx="6"/>
<text class="s" x="100" y="181" text-anchor="middle">numeric</text>
<text class="s m" x="100" y="199" text-anchor="middle">impute, scale</text>
<rect class="bx" x="176" y="158" width="136" height="56" rx="6"/>
<text class="s" x="244" y="181" text-anchor="middle">categorical</text>
<text class="s m" x="244" y="199" text-anchor="middle">impute, one-hot</text>
<rect class="bx" x="320" y="158" width="128" height="56" rx="6"/>
<text class="s" x="384" y="181" text-anchor="middle">binary</text>
<text class="s m" x="384" y="199" text-anchor="middle">passthrough</text>
<path class="ln" d="M240,230 V246" marker-end="url(#p04c4ah)"/>
<rect class="bxo" x="120" y="250" width="240" height="40" rx="6"/>
<text class="h" x="240" y="275" text-anchor="middle">logistic regression</text>
<text class="s m" x="240" y="316" text-anchor="middle">P(subscribe), then a ranked call list</text>
</svg>
<figcaption>Everything that learns from data sits inside the pipeline, so a fold's validation rows never touch the imputer, the scaler or the encoder.</figcaption>
</figure>

## Milestones

| # | Milestone | What you do | Done when |
|---|---|---|---|
| M0 | Frame the decision | Write who decides, the capacity, the metric, the cost of a call and the value of a conversion. | Five lines at the top of the report: decision, capacity, metric, cost, value. |
| M1 | Audit the data | Profile all 16 inputs: dtype, missing, cardinality, and whether each is known before or after the call. | A column table with a "known when" column and an explicit list of leaky fields. |
| M2 | Split honestly | Cut the rows 60/20/20 in time order. Never shuffle. | Split sizes and positive rate per split, plus the drift table (ten blocks of rows). |
| M3 | Baseline | Dummy (prior) and one logistic regression inside a `Pipeline`. | Validation ROC-AUC, AP and Brier, and you can say what the dummy scores and why. |
| M4 | Model zoo | At least five families: logistic, naive Bayes, kNN, a tree, a forest, a boosting model. Identical folds for all. | One table with random CV and time-ordered CV side by side. |
| M5 | Tune | At most 12 configurations, validation only. | A config table, the chosen config, and the reason you chose it. |
| M6 | Test once | Write the selection rule down before looking, then score the untouched test rows exactly once. | Test ROC-AUC, AP, AP lift, Brier, precision@k, recall@k, and the number of test evaluations (must be 1). |
| M7 | Decision layer | Capacity curve, profit cut-off, calibration check. | A capacity table, one recommended cut-off with expected profit, and a calibration plot or table. |
| M8 | Memo | One page for the manager. | At most one page: what you did, what you found, what to do Monday, what you do not trust. |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Nine milestones in a snaking path, from framing the question to writing the memo.">
<line class="ln" x1="88" y1="50" x2="222" y2="50"/>
<line class="ln" x1="258" y1="50" x2="392" y2="50"/>
<path class="ln" d="M428,50 H448 V150 H428"/>
<line class="ln" x1="392" y1="150" x2="258" y2="150"/>
<line class="ln" x1="222" y1="150" x2="88" y2="150"/>
<path class="ln" d="M52,150 H32 V250 H52"/>
<line class="ln" x1="88" y1="250" x2="222" y2="250"/>
<line class="ln" x1="258" y1="250" x2="392" y2="250"/>
<circle class="bxa" cx="70" cy="50" r="18"/><text class="s" x="70" y="54" text-anchor="middle">M0</text>
<circle class="bxa" cx="240" cy="50" r="18"/><text class="s" x="240" y="54" text-anchor="middle">M1</text>
<circle class="bxa" cx="410" cy="50" r="18"/><text class="s" x="410" y="54" text-anchor="middle">M2</text>
<circle class="bxa" cx="410" cy="150" r="18"/><text class="s" x="410" y="154" text-anchor="middle">M3</text>
<circle class="bxa" cx="240" cy="150" r="18"/><text class="s" x="240" y="154" text-anchor="middle">M4</text>
<circle class="bxa" cx="70" cy="150" r="18"/><text class="s" x="70" y="154" text-anchor="middle">M5</text>
<circle class="bxa" cx="70" cy="250" r="18"/><text class="s" x="70" y="254" text-anchor="middle">M6</text>
<circle class="bxa" cx="240" cy="250" r="18"/><text class="s" x="240" y="254" text-anchor="middle">M7</text>
<circle class="bxa" cx="410" cy="250" r="18"/><text class="s" x="410" y="254" text-anchor="middle">M8</text>
<text class="s m" x="70" y="86" text-anchor="middle">frame</text>
<text class="s m" x="240" y="86" text-anchor="middle">audit</text>
<text class="s m" x="410" y="86" text-anchor="middle">split</text>
<text class="s m" x="410" y="186" text-anchor="middle">baseline</text>
<text class="s m" x="240" y="186" text-anchor="middle">model zoo</text>
<text class="s m" x="70" y="186" text-anchor="middle">tune</text>
<text class="s m" x="70" y="286" text-anchor="middle">test once</text>
<text class="s m" x="240" y="286" text-anchor="middle">capacity</text>
<text class="s m" x="410" y="286" text-anchor="middle">memo</text>
</svg>
<figcaption>The order matters: each milestone produces the artifact the next one needs.</figcaption>
</figure>

Three notes on the milestones:

- **M2 is the one people skip.** It takes ten minutes and it decides whether every later number means anything.
- **M6 is a budget, not a step.** Count how often you look at test. If you looked to choose the model, the cut-off or the features, it is no longer test, and the last number on your page is a validation number wearing a costume.
- **M7 is where a model becomes a decision.** A model that ranks well but has no cut-off has not answered the manager's question.

## Rubric

| Criterion | Points | Full marks |
|---|---|---|
| Leakage and data audit | 20 | `duration` absent from every scored model, one ablation showing what it does, `pdays` handled correctly, `"unknown"` treated as missing. |
| Splitting and CV honesty | 15 | Chronological splits, time-ordered CV, no preprocessing fitted outside the pipeline. |
| Model comparison and tuning | 15 | At least five families on identical folds, a dummy baseline, at most 12 tuning configs, validation only. |
| Metrics and interpretation | 15 | AUC, AP and Brier together, precision@k for the real capacity, accuracy not used as the headline. |
| Decision layer | 15 | Capacity curve, cut-off from validation, calibration shown with its cause. |
| Reproducibility | 10 | One command rebuilds all tables, fixed seed, pinned environment. |
| Communication | 10 | Memo is one page, numbers match the tables, limitations stated. |
| **Total** | **100** | |

## Reference solution

The reference lives in the repo at `content/topics/part04-capstone/reference_solution/`: `run.py` (about 270 lines) and `results.md` (every number below). It runs in about half a minute with `python run.py`; `--quick` skips kNN, and `--csv path/to/bank-full.csv` uses a local copy.

What it does, in order:

1. Loads the CSV, downloading it once if needed, and drops `duration`.
2. Derives `contacted_before` and `days_since_contact` from `pdays`, then drops `pdays`.
3. Cuts the rows chronologically 60/20/20: 27,126 train, 9,042 validation, 9,043 test. Positive rate 5.0%, 11.8%, 31.6%.
4. Measures the leakage ablation: the same logistic regression with and without `duration`, under time-ordered CV.
5. Compares seven models plus a dummy under random stratified CV and under time-ordered CV.
6. Scores them on validation, tunes a small boosting grid, and picks a model with a rule fixed in advance: best validation AUC, and within 0.01 of the best, the best Brier score.
7. Evaluates that model once on test, with a 500-resample bootstrap interval.
8. Builds the capacity curve, expected-value cut-offs, calibration table and permutation importance.
9. Runs k-means on five numeric columns as the unsupervised view.

### The numbers

**Leakage ablation** (logistic regression, `TimeSeriesSplit(4)` on train):

| Features | ROC-AUC | AP |
|---|---|---|
| before-call features only | 0.535 | 0.066 |
| plus `duration` | 0.912 | 0.483 |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Adding call duration lifts the same logistic regression from 0.535 to 0.912 ROC-AUC.">
<defs><marker id="p04c3ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="120" y="15" width="240" height="44" rx="6"/>
<text class="h" x="240" y="42" text-anchor="middle">same model, same split</text>
<path class="ln" d="M240,59 V74 H120 V92" marker-end="url(#p04c3ah)"/>
<path class="ln" d="M240,74 H360 V92" marker-end="url(#p04c3ah)"/>
<rect class="bx" x="30" y="95" width="180" height="52" rx="6"/>
<text class="s" x="120" y="117" text-anchor="middle">features known</text>
<text class="s" x="120" y="134" text-anchor="middle">before the call</text>
<rect class="bxw" x="270" y="95" width="180" height="52" rx="6"/>
<text class="s" x="360" y="117" text-anchor="middle">plus call duration</text>
<text class="s" x="360" y="134" text-anchor="middle">(known after the call)</text>
<path class="ln" d="M120,147 V177" marker-end="url(#p04c3ah)"/>
<path class="lw" d="M360,147 V177" marker-end="url(#p04c3ah)"/>
<rect class="bx" x="30" y="180" width="180" height="48" rx="6"/>
<text class="h" x="120" y="210" text-anchor="middle">ROC-AUC 0.535</text>
<rect class="bxw" x="270" y="180" width="180" height="48" rx="6"/>
<text class="h wa" x="360" y="210" text-anchor="middle">ROC-AUC 0.912</text>
</svg>
<figcaption>The leak does not look like a bug: it looks like a much better model. Duration is only known after the call, so it cannot be used to choose whom to call.</figcaption>
</figure>

**Model zoo on train**, ROC-AUC under two kinds of CV:

| Model | Random CV | Time-ordered CV |
|---|---|---|
| random forest | 0.626 | 0.523 |
| hist gradient boosting | 0.624 | 0.514 |
| logistic | 0.615 | 0.535 |
| logistic (balanced) | 0.615 | 0.514 |
| decision tree | 0.603 | 0.511 |
| naive Bayes | 0.580 | 0.504 |
| kNN (k=25) | 0.567 | 0.508 |
| dummy (prior) | 0.500 | 0.500 |

**Validation**, where the model choice happens:

| Model | ROC-AUC | AP | AP lift | Accuracy at 0.5 | Brier |
|---|---|---|---|---|---|
| logistic (balanced) | 0.620 | 0.162 | 1.377 | 0.475 | 0.273 |
| logistic | 0.617 | 0.161 | 1.362 | 0.882 | 0.104 |
| random forest | 0.600 | 0.155 | 1.311 | 0.874 | 0.131 |
| naive Bayes | 0.597 | 0.155 | 1.319 | 0.777 | 0.208 |
| hist gradient boosting | 0.580 | 0.146 | 1.241 | 0.882 | 0.107 |
| dummy (prior) | 0.500 | 0.118 | 1.000 | 0.882 | 0.109 |

The two logistics are within 0.003 AUC, so the Brier tie-break picks the plain one: 0.104 against 0.273. The balanced model ranks slightly better and lies badly about probabilities.

**Test, evaluated once** (last 20%, later in time; prevalence 31.6%):

| ROC-AUC | AP | AP lift | Accuracy at 0.5 | Brier | Precision@20% | Recall@20% |
|---|---|---|---|---|---|---|
| 0.675 | 0.446 | 1.411 | 0.675 | 0.271 | 0.507 | 0.321 |

95% bootstrap interval, 500 resamples: ROC-AUC 0.664 to 0.686, AP 0.432 to 0.463.

**Capacity** (test rows):

| Calls | Share | Precision | Lift |
|---|---|---|---|
| 452 | 5% | 0.412 | 1.303 |
| 904 | 10% | 0.454 | 1.436 |
| 1,808 | 20% | 0.507 | 1.606 |
| 2,712 | 30% | 0.494 | 1.564 |
| 4,521 | 50% | 0.435 | 1.378 |

At the 20% capacity that is 917 subscribers among 1,808 calls, against 571 if the same calls were placed at random: 346 more conversions for the same phone bill.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Of 1,808 calls, random calling finds 571 subscribers and the top-ranked calls find 917.">
<text class="s m" x="20" y="28">same 1,808 calls, two ways to pick them</text>
<text class="s" x="20" y="91">random</text>
<rect class="bx" x="110" y="68" width="320" height="36" rx="4"/>
<rect class="fm" x="110" y="68" width="101" height="36" rx="4"/>
<text class="s" x="221" y="91">571 subscribers (31.6%)</text>
<text class="s" x="20" y="161">top 20%</text>
<rect class="bx" x="110" y="138" width="320" height="36" rx="4"/>
<rect class="fa" x="110" y="138" width="162" height="36" rx="4"/>
<text class="s" x="282" y="161">917 subscribers (50.7%)</text>
<text class="s ok" x="110" y="196">+346 more subscribers from the same number of calls</text>
</svg>
<figcaption>The model does not create more customers; it changes the order of the list. Same calls, more conversions.</figcaption>
</figure>

**Cut-offs from expected value**, chosen on validation and scored on test:

| Value per conversion | Cost per call | Cut-off | Calls | Realised profit |
|---|---|---|---|---|
| 20 | 5 | 0.25 | 634 | 2,110 |
| 40 | 5 | 0.13 | 1,005 | 13,535 |
| 100 | 5 | 0.05 | 4,053 | 162,835 |
| 100 | 1 | 0.01 | 8,364 | 268,936 |

With the finance constants (€100 per conversion, €5 per call) the rule calls 4,053 of the 9,043 test customers and realises €162,835. That is a test-period number: the cut-off was chosen on validation, where the conversion rate was 11.8%, and the test period converts at 31.6%.

## Reading the numbers

1. **The leak is the biggest number on the page.** The same model goes from 0.535 to 0.912 ROC-AUC when `duration` is added, and AP from 0.066 to 0.483. Nothing else you do moves a score that much. If your best model looks great, check for this first.
2. **Random CV flatters every model.** The random forest scores 0.626 with shuffled folds and 0.523 with time-ordered folds. Every model collapses to roughly 0.50-0.535 once the future is not in the training set. Real skill is small and fragile.
3. **The test score (0.675) is higher than the time-ordered CV score (0.535), and that is not good news.** The last period converts at 31.6% instead of 5%, and the ranking is easier there. It is one window, one draw: the bootstrap interval (0.664-0.686) measures sampling noise inside that window, not the risk that next year looks different. Do not read the third decimal as truth.
4. **Accuracy says the model is useless; the capacity table says it is not.** At a 0.5 threshold, accuracy is 0.675, while always predicting `no` gets 0.684. A useful ranker can lose to a constant on accuracy, which is why accuracy is the wrong headline for an 11.7% (or 31.6%) positive class.
5. **Calibration breaks under drift.** Expected calibration error on test is 0.228. In the lowest bin the model predicts 0.8% and observes 12.4%; in the top bin it predicts 45.7% and observes 45.3%. It ranks reasonably and is wrong about levels, because it learned a 5% world and was scored in a 32% one. Recalibrate on the most recent data before you promise anyone a probability.
6. **What the model leans on** (permutation importance, summed back to source columns): `days_since_contact` 0.054, `poutcome` 0.023, `previous` 0.009, `month` 0.007. That is mostly "was this customer contacted before, and how did it go?", which is plausible, and a warning: `month` is a campaign-calendar artifact, not a customer property.
7. **The unsupervised view gives a second angle.** k-means on five numeric columns splits the test rows into segments that convert at 24.5% (n=2,820, youngest), 36.6% (n=4,427, older and higher balance), 30.2% (n=1,601, oldest), 32.9% (n=173, very high balance) and 13.6% (n=22, called eleven times on average). The biggest segment converts best; the most-called small one converts worst.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Reliability diagram: most points sit above the diagonal, so the model under-predicts.">
<line class="gr" x1="60" y1="200" x2="430" y2="200"/>
<line class="gr" x1="60" y1="200" x2="60" y2="40"/>
<line class="gr" x1="60" y1="200" x2="60" y2="206"/>
<line class="gr" x1="240" y1="200" x2="240" y2="206"/>
<line class="gr" x1="420" y1="200" x2="420" y2="206"/>
<line class="gr" x1="54" y1="120" x2="60" y2="120"/>
<line class="gr" x1="54" y1="40" x2="60" y2="40"/>
<text class="s m" x="60" y="220" text-anchor="middle">0</text>
<text class="s m" x="240" y="220" text-anchor="middle">25%</text>
<text class="s m" x="420" y="220" text-anchor="middle">50%</text>
<text class="s m" x="50" y="204" text-anchor="end">0</text>
<text class="s m" x="50" y="124" text-anchor="end">30%</text>
<text class="s m" x="50" y="44" text-anchor="end">60%</text>
<text class="s m" x="240" y="240" text-anchor="middle">predicted probability</text>
<text class="s m" x="60" y="28" text-anchor="middle">observed share</text>
<line class="ln dash" x1="60" y1="200" x2="420" y2="67"/>
<text class="s m" x="250" y="158" text-anchor="middle">perfect calibration</text>
<polyline class="la" points="66,167 73,150 80,149 85,145 90,128 96,119 104,96 118,75 139,50 389,79"/>
<circle class="fa" cx="66" cy="167" r="3"/>
<circle class="fa" cx="73" cy="150" r="3"/>
<circle class="fa" cx="80" cy="149" r="3"/>
<circle class="fa" cx="85" cy="145" r="3"/>
<circle class="fa" cx="90" cy="128" r="3"/>
<circle class="fa" cx="96" cy="119" r="3"/>
<circle class="fa" cx="104" cy="96" r="3"/>
<circle class="fa" cx="118" cy="75" r="3"/>
<circle class="fa" cx="139" cy="50" r="3"/>
<circle class="fa" cx="389" cy="79" r="3"/>
</svg>
<figcaption>Points above the dashed line mean the model predicted less than actually happened: 0.8% predicted against 12.4% observed in the lowest bin.</figcaption>
</figure>

## Stretch goals

1. **Recalibrate for the future.** Fit isotonic or Platt scaling on the last part of train, then measure the calibration error on test before and after. Does it help when the base rate triples?
2. **Drift monitor.** Rolling AUC by month and a population-stability index per feature. Write down what value would page you.
3. **Uplift instead of response.** A customer who would have subscribed anyway wastes a call. With a control group, model the incremental effect of calling (two-model or causal forest) instead of P(subscribe).
4. **Cost-sensitive tuning.** The reference picks the cut-off by expected value; go further with a profit curve and a bootstrap band around it, so the recommendation survives the uncertainty.
5. **Explain the top four features.** SHAP or partial dependence for `days_since_contact`, `poutcome`, `previous` and `month`, and check that they are not just time proxies.
6. **A second dataset.** `bank-additional-full.csv` (41,188 rows, 20 inputs) in the same archive adds macro-economic indicators and `day_of_week`. Does the drift story change?
7. **Ship it.** A tiny FastAPI service that scores one customer row, plus a batch scorer that turns the weekly list into a ranked call sheet.
8. **Write the failure memo.** Imagine the model shipped and the conversion rate fell. What do you check first, in what order?
