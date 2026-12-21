# Capstone project for part 03

> **You are the data scientist.** A small California lender prices home-equity lines from census-district data. Pricing runs a plain linear model. An analyst proposes a richer one with every squared and pairwise feature. Your job is not to fit the richest model; it is to decide, with evidence, whether the richer model should ship.

## The brief

Answer one question: **does the expanded model beat the baseline out of sample by enough to justify deploying it?**

You have the whole of part 03: notation, linear algebra, decompositions, calculus, probability, information theory, estimation and Bayes, and statistical inference. Use each one where it earns its place, not as a checklist.

Deliver a repository with:

1. `run.py` that reproduces every number and figure from the raw CSV in under five minutes on CPU.
2. `tests.py` whose asserts encode each milestone's done-check.
3. `memo.md`, one page: the recommendation, the interval, the decision rule and the limitations.
4. `results.json` with the numbers the memo quotes.

Rules that make the result believable:

- Split once. The test rows are opened at the end, for the final numbers only.
- Every choice (features, lambda, components) is made inside the training rows.
- Fix every seed. A second run must print the same numbers.
- `pandas`, `matplotlib` and `scipy.stats` for I/O and distribution functions are fine. The split, PCA, least squares, gradients, ridge, posterior and tests are yours to write.

## The data

**California Housing** (Pace & Barry, 1997), from the 1990 US census: one row per census block group, typically 600 to 3,000 people.

| | |
|---|---|
| Rows | 20,640 |
| Features | 8: median income, house age, average rooms, average bedrooms, population, average occupancy, latitude, longitude |
| Target | median house value, in $100,000 units |
| Loader | [`sklearn.datasets.fetch_california_housing`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) |
| Original | [StatLib `houses.zip`](https://lib.stat.cmu.edu/datasets/houses.zip) |
| CSV mirror used by the starter | [ageron/handson-ml2 `housing.csv`](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv) |

Four facts about this table will bite you, so put them on your data card:

- **The target is capped.** Values above $500,000 were recorded as 500,001: 965 rows, 4.68% of the data, share that one number. A model cannot learn how expensive those districts really are, and a squared-error metric will spend a lot of effort on them. Say what you do about it (keep, drop, or treat as censored) and why.
- **Median income is capped too**, at 15.0001 (49 rows). Any statement about income above that is extrapolation.
- **Several features are heavy-tailed.** Average rooms, bedrooms, occupancy and population have a few resort districts with absurd values. The starter takes `log1p` before standardizing; that is a fixed, documented choice, not a knob to tune.
- **A row is a district, not a house**, and the raw CSV has 207 missing `total_bedrooms`. Fill or drop, but say which.

## The starter

`starter/data.py` has the loader, the one split and the standardization; `starter/capstone.py` has the shape checks and one stub per milestone. From the project root `content/projects/03-math-capstone`, get the data once with `python download_data.py` (writes `data/housing.csv`, about 1.4 MB, ignored by git), then:

```python
X, y = data.load("data/housing.csv")          # (20640, 8), (20640,)
(Xtr, ytr), (Xva, yva), (Xte, yte) = data.split(X, y)
Ztr = data.standardize(Xtr, Xtr)              # mu and sd from the training rows only
Zva = data.standardize(Xtr, Xva)              # never fit on validation or test
A = models.add_intercept(Ztr)                 # (12384, 9)
```

The starter lives at [content/projects/03-math-capstone/starter](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/projects/03-math-capstone/starter).

## What good looks like

A pass is not "the expanded model has a lower RMSE". A pass is a chain of evidence: the structure is measured, the fit is checked against its own gradient, the uncertainty has two independent estimates, the posterior covers on held-out rows, and the decision survives more than one test. A model that wins on one split and loses on a paired design is a finding, not a failure: report it.

- [Milestones](01-milestones.html): what to build, and the numeric done-check for each.
- [Rubric](02-rubric.html): 100 points, and the red flags that fail a submission.
- [Reference solution](03-reference-solution.html): the tested solution, with its actual numbers.
- [Stretch goals](04-stretch-goals.html): causality, a GLM, EM for the missing values, spatial resampling.

## Picture

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Six milestones in order: data card, structure, model, likelihood, Bayes, and decision, feeding a memo.">
<defs><marker id="p503a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One project, the whole part</text>
<rect class="bxa" x="60" y="36" width="360" height="40" rx="6"/><text x="240" y="61" text-anchor="middle">M0 · data card and one split</text>
<path class="ln" d="M240,76 V94" marker-end="url(#p503a)"/>
<rect class="bx" x="60" y="96" width="360" height="40" rx="6"/><text x="240" y="121" text-anchor="middle">M1 · structure: covariance, eigen, SVD</text>
<path class="ln" d="M240,136 V154" marker-end="url(#p503a)"/>
<rect class="bx" x="60" y="156" width="360" height="40" rx="6"/><text x="240" y="181" text-anchor="middle">M2 · model: QR, gradient, ridge</text>
<path class="ln" d="M240,196 V214" marker-end="url(#p503a)"/>
<rect class="bx" x="60" y="216" width="360" height="40" rx="6"/><text x="240" y="241" text-anchor="middle">M3 · likelihood, entropy, KL</text>
<path class="ln" d="M240,256 V274" marker-end="url(#p503a)"/>
<rect class="bx" x="60" y="276" width="360" height="40" rx="6"/><text x="240" y="301" text-anchor="middle">M4 · Bayes: posterior and coverage</text>
<path class="ln" d="M240,316 V334" marker-end="url(#p503a)"/>
<rect class="bxo" x="60" y="336" width="360" height="40" rx="6"/><text x="240" y="361" text-anchor="middle">M5 · decision: paired test, interval, power</text>
<path class="ln" d="M420,356 H450 V390 H330" marker-end="url(#p503a)"/>
<text class="s m" x="20" y="410">Each milestone leaves an artifact the next one reads; the memo quotes them all.</text>
</svg>
<figcaption>Seven steps, one question: the memo at the end cites every milestone before it.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="The target distribution: most values spread out, with a tall spike at 5.0 where 965 districts are capped.">
<defs><marker id="p503b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The target has a wall at 5.0</text>
<path class="ln" d="M40,210 H450" marker-end="url(#p503b)"/>
<path class="ln" d="M40,210 V40" marker-end="url(#p503b)"/>
<text class="s m" x="440" y="232" text-anchor="end">median house value ($100k)</text>
<rect class="fa" x="60" y="180" width="24" height="30"/>
<rect class="fa" x="94" y="150" width="24" height="60"/>
<rect class="fa" x="128" y="120" width="24" height="90"/>
<rect class="fa" x="162" y="100" width="24" height="110"/>
<rect class="fa" x="196" y="95" width="24" height="115"/>
<rect class="fa" x="230" y="110" width="24" height="100"/>
<rect class="fa" x="264" y="130" width="24" height="80"/>
<rect class="fa" x="298" y="155" width="24" height="55"/>
<rect class="fa" x="332" y="175" width="24" height="35"/>
<rect class="fw" x="380" y="60" width="28" height="150"/>
<text class="s wa" x="394" y="52" text-anchor="middle">965 rows</text>
<text class="s m" x="394" y="228" text-anchor="middle">capped at 5.0</text>
<text class="s m" x="60" y="245">Squared error will chase the wall; decide what those rows mean first.</text>
</svg>
<figcaption>Almost 5% of districts share the maximum value, so the tail is a wall, not a curve.</figcaption>
</figure>
