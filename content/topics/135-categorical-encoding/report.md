# 135 — Categorical Encoding

**Part:** 04 Classical Machine Learning
**Section:** Data Preparation & Feature Engineering
**Status:** done
**Method:** Primary docs and papers (sklearn, pandas, SciPy, CatBoost, Pargent et al.) → formulas and defaults checked → diagrams for the mechanics

## What we are looking at

A model only sees numbers. A categorical column is a set of labels with no arithmetic: `red`, `green`, `blue`. Encoding is the map from labels to numbers. Every map is a hypothesis about the data (no order, a real order, a mean, a bit pattern), and the choice decides what the model can learn. The section covers one-hot, ordinal, frequency, binary, hashing and target encoding, plus the leakage that target encoding invites.

---

## Deep reads

### Source 1: scikit-learn user guide — Preprocessing data (Encoding categorical features)
**URL:** https://scikit-learn.org/stable/modules/preprocessing.html

- Three encoders are documented side by side: `OrdinalEncoder` (one integer column per feature), `OneHotEncoder` (a binary column per level) and `TargetEncoder` (the level's average target, added in sklearn 1.3).
- The guide's example is `["male", "female"]` and `[0, 1, 2]` color codes: one-hot turns the two-value column into `[1,0]` / `[0,1]` and the three-value column into three bits.
- `OrdinalEncoder` with `handle_unknown="use_encoded_value"` and `unknown_value=-1` survives levels it never saw in training; the default `handle_unknown="error"` does not.
- The guide is explicit that ordinal codes imply an order that may not exist, so they are mainly for tree models; one-hot is the safe default for linear models.
- [checked]

### Source 2: sklearn API docs — OneHotEncoder
**URL:** https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html

- Defaults: `categories="auto"`, `drop=None`, `sparse_output=True`, `handle_unknown="error"`, `dtype=float64`.
- `drop="first"` (or `"if_binary"`) removes one column per feature; that is the dummy-variable-trap fix.
- `handle_unknown="ignore"`: an unseen level becomes an all-zero row (and infrequent categories can be grouped with `min_frequency`/`max_categories`).
- `sparse_output=True` returns a SciPy CSR matrix; that is why a 10k-level column does not become 10k dense floats.
- [checked]

### Source 3: sklearn API docs — OrdinalEncoder
**URL:** https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html

- Defaults: `categories="auto"`, `handle_unknown="error"`, `unknown_value=None`, `encoded_missing_value=nan`, `dtype=float64`.
- Missing values get their own code (`nan` by default), so they are not confused with a real level.
- Unseen levels need `handle_unknown="use_encoded_value"` plus an `unknown_value` outside 0..k−1 (commonly −1).
- [checked]

### Source 4: sklearn API docs and example — TargetEncoder
**URL:** https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html
**URL:** https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html

- Added in sklearn 1.3. Defaults include `cv=5`, `smooth="auto"`, `target_type="auto"`; the fit does K-fold cross-fitting internally, so the training matrix it returns is already out-of-fold.
- The example measures the leak on a noisy, high-cardinality feature: without cross-fitting, train R² = 0.858 but test R² = 0.634; with cross-fitting, train R² = 0.800 and test R² = 0.793.
- The train score falling is the point: the first model was memorising the leak, not learning.
- [checked]

### Source 5: sklearn API docs and user guide — FeatureHasher
**URL:** https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.FeatureHasher.html

- Defaults: `n_features=2**20`, `input_type="dict"`, `alternate_sign=True`; the hash is MurmurHash3 (32-bit).
- Stateless: no vocabulary is learned, so a level seen for the first time at serving time still maps to a slot.
- `alternate_sign=True` gives the slot a + or − sign from the hash, which keeps the inner product unbiased in expectation even when levels collide.
- [checked]

### Source 6: pandas API docs — get_dummies
**URL:** https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html

- One column per level, named `prefix_level`; `drop_first=False` and `dummy_na=False` are the defaults.
- With `dummy_na=False`, a missing value becomes an all-zero row; with `dummy_na=True` it gets its own column.
- It is a convenience for DataFrames, not a stateful transformer: calling it on train and test separately can produce different column sets, so the frames must be aligned.
- [checked]

### Source 7: SciPy API docs — csr_matrix
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html

- Compressed Sparse Row stores three arrays: `data` (the non-zeros), `indices` (their column numbers) and `indptr` (where each row starts in the first two arrays).
- Memory is O(nnz + n), not O(n·k). A one-hot row has exactly one non-zero, so nnz = n.
- Fast row slicing and matrix-vector products; column work is slower, and adding a dense offset (e.g. centering) destroys the sparsity.

### Source 8: category_encoders docs
**URL:** https://contrib.scikit-learn.org/category_encoders/binary.html
**URL:** https://contrib.scikit-learn.org/category_encoders/targetencoder.html

- `BinaryEncoder` turns the integer code into binary digits and makes one column per bit: k levels need `ceil(log2 k)` columns (8 levels → 3 columns).
- `TargetEncoder` is the smoothed target mean; the docs show the leakage problem when the encoding is fit on the same rows it is applied to, and recommend a nested/out-of-fold scheme.
- [checked]

### Source 9: CatBoost docs and paper
**URL:** https://catboost.ai/docs/concepts/algorithm-main-stages_cat-to-numberic.html
**URL:** https://arxiv.org/abs/1706.09516

- CatBoost computes CTR = `(countInClass + prior) / (totalCount + 1)` for each category.
- It uses ordered target statistics: a random permutation of the rows, and each row is encoded only from the rows before it in that permutation. That is target encoding with a built-in leak guard.
- The paper ("CatBoost: unbiased boosting with categorical features") frames this as fighting the target leakage and "prediction shift" of naive target statistics.
- [checked]

### Source 10: Pargent et al. 2022, Computational Statistics
**URL:** https://link.springer.com/article/10.1007/s00180-022-01207-6

- "Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features."
- Benchmark: 7 encoders × 5 ML algorithms × 24 datasets.
- Regularized target encoding was best overall; integer encoding was acceptable only for tree-based models; one-hot degrades as cardinality grows.
- [checked]

### Source 11: Wikipedia
**URL:** https://en.wikipedia.org/wiki/One-hot
**URL:** https://en.wikipedia.org/wiki/Sparse_matrix
**URL:** https://en.wikipedia.org/wiki/Dummy_variable_(statistics)
**URL:** https://en.wikipedia.org/wiki/Feature_hashing

- One-hot: exactly one bit per row is 1; the state machine and "no implied order" framing.
- Sparse matrix: the fraction of non-zeros for one-hot is 1/k per row.
- Dummy variable: the dummy-variable trap is perfect multicollinearity when all k dummies are kept next to an intercept.
- Feature hashing (the hashing trick): `h(level) mod m`, collisions are the price of fixed memory; introduced to ML by Weinberger et al. 2009.

---

## The core problem: integer codes are a lie

A label encoder maps `{red, green, blue}` to `{0, 1, 2}`. Nothing in the data said `blue = 2 × red`, but a linear model or a KNN now believes it: the distance `red→green` equals `green→blue`, and `blue` is "twice" `red`. Trees can still split on `code ≤ 1`, so the lie is mostly harmless there. For linear models, distances and neural nets it is not.

Any encoding is a hypothesis. Name it before picking one:

- one-hot: no level is closer to another; every level gets its own direction.
- ordinal: there is a real order (S < M < L).
- target: the level's average response is what matters.
- frequency: how often the level appears is what matters.
- hashing: only a fixed-size fingerprint of the level matters.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="The same three levels red, green, blue as integer codes 0, 1, 2 on a number line, versus one-hot rows. The number line implies green is between red and blue and blue is twice red.">
<text class="h" x="20" y="24">Integer codes invent a geometry</text>
<path class="ln" d="M40,70 H420"/>
<path class="ln" d="M60,60 V80"/>
<path class="ln" d="M220,60 V80"/>
<path class="ln" d="M380,60 V80"/>
<text class="mono" x="60" y="102" text-anchor="middle">0</text>
<text class="mono" x="220" y="102" text-anchor="middle">1</text>
<text class="mono" x="380" y="102" text-anchor="middle">2</text>
<text class="s" x="60" y="52" text-anchor="middle">red</text>
<text class="s" x="220" y="52" text-anchor="middle">green</text>
<text class="s" x="380" y="52" text-anchor="middle">blue</text>
<text class="s wa" x="240" y="128" text-anchor="middle">implies green is between red and blue</text>
<text class="h" x="20" y="166">One-hot: three independent directions</text>
<rect class="bxa" x="40" y="180" width="48" height="26"/>
<text class="mono" x="64" y="198" text-anchor="middle">1</text>
<rect class="bx" x="88" y="180" width="48" height="26"/>
<text class="mono m" x="112" y="198" text-anchor="middle">0</text>
<rect class="bx" x="136" y="180" width="48" height="26"/>
<text class="mono m" x="160" y="198" text-anchor="middle">0</text>
<text class="s m" x="200" y="198">red</text>
<rect class="bx" x="40" y="210" width="48" height="26"/>
<text class="mono m" x="64" y="228" text-anchor="middle">0</text>
<rect class="bxa" x="88" y="210" width="48" height="26"/>
<text class="mono" x="112" y="228" text-anchor="middle">1</text>
<rect class="bx" x="136" y="210" width="48" height="26"/>
<text class="mono m" x="160" y="228" text-anchor="middle">0</text>
<text class="s m" x="200" y="228">green</text>
</svg>
<figcaption>Codes 0, 1, 2 put the levels on a line with fake distances; one-hot gives each level its own axis.</figcaption>
</figure>

## One-hot encoding

One column per level, a 1 in the column of the row's level, 0 elsewhere. It assumes nothing about order and is the default for linear models and neural nets.

- Shape: k columns per feature (k−1 with `drop="first"`).
- The dummy-variable trap: with an intercept, the k dummies sum to 1, so they are perfectly collinear with it. The design matrix is singular. Drop one dummy for unregularized linear models; regularized models and trees do not care.
- Unseen levels: `handle_unknown="ignore"` makes an all-zero row (indistinguishable from "level dropped by `drop`", a subtle bug); `"error"` is the default and fails loudly.
- Missing values get their own column, so `NaN` is not silently mixed with a level.
- Cost: k columns per feature. For a 50k-level user ID, that is a wide, nearly empty matrix, and every new level is a new column.

pandas `get_dummies` is the quick DataFrame version (default `drop_first=False`, `dummy_na=False`), but it has no state: run it separately on train and test and the column sets differ. That is why the sklearn encoders (fit on train, transform test) are the ones you put in a pipeline.

## Sparse storage: why one-hot is not as fat as it looks

A one-hot row has exactly one non-zero. Storing n rows × k dense float64 would cost 8·n·k bytes; storing only non-zeros costs O(n).

CSR (compressed sparse row) is three arrays:

- `data`: the non-zero values, one per row for one-hot (all 1.0).
- `indices`: the column of each non-zero (the level of each row).
- `indptr`: length n+1; row i is `data[indptr[i]:indptr[i+1]]`.

So a 1M-row, 50k-level column is ~1M floats + 1M int32 indices + 1M int32 pointers, tens of MB, not 400 GB. sklearn's `OneHotEncoder` returns CSR by default (`sparse_output=True`). The catch: any dense operation (centering, scaling with `with_mean=True`, a dense model) turns the zeros into real memory. Use models and scalers that accept sparse input.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three one-hot rows red, green, blue over columns red, green, blue become CSR arrays: data 1 1 1, indices 0 1 2, indptr 0 1 2 3.">
<text class="h" x="20" y="24">One-hot matrix → CSR arrays</text>
<text class="s m" x="20" y="58">rows</text>
<text class="s m" x="130" y="50" text-anchor="middle">red</text>
<text class="s m" x="180" y="50" text-anchor="middle">green</text>
<text class="s m" x="230" y="50" text-anchor="middle">blue</text>
<text class="s mono m" x="20" y="82">red</text>
<rect class="bxa" x="106" y="64" width="48" height="26"/>
<text class="mono" x="130" y="82" text-anchor="middle">1</text>
<rect class="bx" x="156" y="64" width="48" height="26"/>
<text class="mono m" x="180" y="82" text-anchor="middle">0</text>
<rect class="bx" x="206" y="64" width="48" height="26"/>
<text class="mono m" x="230" y="82" text-anchor="middle">0</text>
<text class="s mono m" x="20" y="112">green</text>
<rect class="bx" x="106" y="94" width="48" height="26"/>
<text class="mono m" x="130" y="112" text-anchor="middle">0</text>
<rect class="bxa" x="156" y="94" width="48" height="26"/>
<text class="mono" x="180" y="112" text-anchor="middle">1</text>
<rect class="bx" x="206" y="94" width="48" height="26"/>
<text class="mono m" x="230" y="112" text-anchor="middle">0</text>
<text class="s mono m" x="20" y="142">blue</text>
<rect class="bx" x="106" y="124" width="48" height="26"/>
<text class="mono m" x="130" y="142" text-anchor="middle">0</text>
<rect class="bx" x="156" y="124" width="48" height="26"/>
<text class="mono m" x="180" y="142" text-anchor="middle">0</text>
<rect class="bxa" x="206" y="124" width="48" height="26"/>
<text class="mono" x="230" y="142" text-anchor="middle">1</text>
<path class="la" d="M270,100 H320" marker-end="url(#t135a)"/>
<defs><marker id="t135a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="336" y="60">CSR</text>
<text class="s mono" x="336" y="88">data  = [1, 1, 1]</text>
<text class="s mono" x="336" y="112">index = [0, 1, 2]</text>
<text class="s mono" x="336" y="136">ptr   = [0, 1, 2, 3]</text>
<text class="s m" x="20" y="186">nnz = n = 3, not n × k = 9.</text>
<text class="s m" x="20" y="208">Memory is O(nnz + n), so a one-hot column</text>
<text class="s m" x="20" y="228">costs O(rows), not rows × levels.</text>
</svg>
<figcaption>Only the ones are stored: for one-hot, one value, one column index and one row pointer per row.</figcaption>
</figure>

## Ordinal encoding

One column, `0..k−1`, in sorted or given order. It is the cheapest encoding and the most honest one when the order is real (S < M < L, 1 < 2 < 3 stars). For an unordered column it is a bet that the model can undo the fake order, which trees can and linear models mostly cannot.

- `OrdinalEncoder`: `handle_unknown="use_encoded_value"` with `unknown_value=-1` for serving-time safety; missing values are encoded as `nan` by default.
- Pargent et al.: integer encoding was acceptable only for tree-based models in their benchmark.
- It is also the step before binary and hashing encoders: both start from the integer code.

## Frequency (count) encoding

Replace a level with its count (or share) in the training data. It is one column, carries "popularity", and helps when the count itself is predictive (rare fraud merchant, common country).

- Collapses levels with equal counts into one value.
- Unseen level at test time → count 0; decide whether that means "rare" or "unknown".
- Counts must come from train only. Using the full dataset leaks the test composition into training.

## Binary encoding

Take the ordinal code, write it in base 2, and give each bit its own column. k levels need `ceil(log2 k)` columns: 8 levels → 3 columns, 1000 levels → 10. It is a middle ground between one-hot (k columns) and ordinal (1 column), with fewer columns than one-hot but no fake distance as strong as ordinal's. Bits are not interpretable, so it is mostly for trees and for memory-bound settings. `category_encoders.BinaryEncoder` does exactly this.

## Hashing (the hashing trick)

Map a level to a slot with a hash: `slot = h(level) mod m`, with m fixed in advance (sklearn `FeatureHasher` default `n_features=2**20`, MurmurHash3).

- Stateless: no vocabulary to store or update; new levels at serving time are fine; works streaming.
- Fixed memory: m columns no matter how many levels.
- Collisions: two levels can share a slot. With `alternate_sign=True`, each slot gets a + or − sign from the hash, so colliding features cancel in expectation and the inner product is preserved in expectation.
- The price: you cannot invert a slot back to a level, collisions add noise, and m must be chosen (too small → many collisions, too big → wasted memory).

This is the standard trick for text (word → hashed n-gram) and for very high cardinality IDs.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Four levels red, green, blue and yellow hashed modulo 4 into slots. Red and yellow both land in slot 1, a collision; the other two take slots 0 and 3.">
<text class="h" x="20" y="24">hashing: h(level) mod 4</text>
<rect class="bx" x="30" y="50" width="80" height="28" rx="4"/>
<text class="s mono" x="70" y="69" text-anchor="middle">red</text>
<rect class="bx" x="30" y="90" width="80" height="28" rx="4"/>
<text class="s mono" x="70" y="109" text-anchor="middle">green</text>
<rect class="bx" x="30" y="130" width="80" height="28" rx="4"/>
<text class="s mono" x="70" y="149" text-anchor="middle">blue</text>
<rect class="bx" x="30" y="170" width="80" height="28" rx="4"/>
<text class="s mono" x="70" y="189" text-anchor="middle">yellow</text>
<path class="la" d="M110,64 Q170,64 200,84" marker-end="url(#t135b)"/>
<path class="la" d="M110,104 Q170,104 200,104" marker-end="url(#t135b)"/>
<path class="la" d="M110,144 Q170,144 200,124" marker-end="url(#t135b)"/>
<path class="lw" d="M110,184 Q170,184 200,144" marker-end="url(#t135c)"/>
<defs><marker id="t135b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t135c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="210" y="50" width="90" height="28" rx="4"/>
<text class="s mono m" x="255" y="69" text-anchor="middle">slot 0</text>
<rect class="bxw" x="210" y="90" width="90" height="28" rx="4"/>
<text class="s mono wa" x="255" y="109" text-anchor="middle">slot 1</text>
<rect class="bx" x="210" y="130" width="90" height="28" rx="4"/>
<text class="s mono m" x="255" y="149" text-anchor="middle">slot 2</text>
<rect class="bx" x="210" y="170" width="90" height="28" rx="4"/>
<text class="s mono m" x="255" y="189" text-anchor="middle">slot 3</text>
<text class="s wa" x="330" y="108">red and yellow collide</text>
<text class="s m" x="20" y="222">Fixed m columns, no vocabulary, new levels still fit.</text>
</svg>
<figcaption>Hashing is one-hot after folding the columns: fixed memory, but two levels can share a slot.</figcaption>
</figure>

## Target encoding

Replace a level with the mean target of the rows that have it: `price_mean["city"]`. One column, very strong for high cardinality, and the classic way to leak the answer into the features.

Raw version: `enc(c) = mean(y | level = c)`.

Two problems and two fixes:

1. **Small counts are noisy.** A level with 2 rows gets a mean of 2 numbers. Fix: smoothing toward the global prior
   `enc(c) = (n_c · mean_c + m · prior) / (n_c + m)`,
   with m controlling shrinkage. sklearn's `TargetEncoder` has `smooth="auto"`; CatBoost uses `prior` and `+1` in the denominator: `(countInClass + prior) / (totalCount + 1)`.
2. **The row's own target leaks.** If you encode row i using a mean that includes y_i, a high-cardinality level (say a unique user ID) encodes y_i almost exactly, and the model just reads the answer. Train score looks great, test collapses.

Fix for 2: out-of-fold (cross-fitted) encoding. Split the training rows into K folds; fold i is encoded with the mean of the other K−1 folds; the test set is encoded with the mean over all training rows. sklearn's `TargetEncoder` does this internally with `cv=5` by default. Leave-one-out encoding is the trap in its purest form: each row's encoding excludes its own target, but with a level of size 1 it is just the global mean of the others, and the model can still invert the encoding to recover y_i.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Five folds in a row. For the highlighted fold 2, the mean target of folds 1, 3, 4 and 5 is used to encode it, never its own rows. The test set is encoded with the mean over all five folds.">
<text class="h" x="20" y="24">Cross-fitting the target mean</text>
<text class="s m" x="20" y="48">train rows split into 5 folds</text>
<rect class="bxo" x="30" y="60" width="60" height="30"/>
<text class="s mono" x="60" y="80" text-anchor="middle">1</text>
<rect class="bxw" x="96" y="60" width="60" height="30"/>
<text class="s mono" x="126" y="80" text-anchor="middle">2</text>
<rect class="bxo" x="162" y="60" width="60" height="30"/>
<text class="s mono" x="192" y="80" text-anchor="middle">3</text>
<rect class="bxo" x="228" y="60" width="60" height="30"/>
<text class="s mono" x="258" y="80" text-anchor="middle">4</text>
<rect class="bxo" x="294" y="60" width="60" height="30"/>
<text class="s mono" x="324" y="80" text-anchor="middle">5</text>
<text class="s wa" x="126" y="110" text-anchor="middle">encode with</text>
<text class="s wa" x="126" y="128" text-anchor="middle">folds 1,3,4,5</text>
<path class="lw" d="M126,136 V160" marker-end="url(#t135d)"/>
<defs><marker id="t135d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="66" y="168" width="120" height="30" rx="4"/>
<text class="s mono" x="126" y="188" text-anchor="middle">mean(y | c, ¬fold 2)</text>
<text class="s m" x="20" y="228">test rows: mean over all 5 folds. Never the row's own y.</text>
</svg>
<figcaption>Each training fold gets the mean of the other folds; only the untouched test set sees the full-train mean.</figcaption>
</figure>

CatBoost goes one step further: a random permutation of the rows, and each row is encoded only from rows before it in that permutation (ordered target statistics), which removes the leak without K separate fits.

## Choosing an encoder

| Situation | Use |
|---|---|
| Low cardinality, linear/NN/KNN | one-hot (drop one if unregularized linear + intercept) |
| Real order (S/M/L) | ordinal |
| Tree models, medium cardinality | ordinal (cheap) |
| Very high cardinality, linear/NN | target encoding (cross-fitted, smoothed) |
| Very high cardinality, trees | target encoding or CatBoost's ordered CTR |
| Streaming / unseen levels forever | hashing |
| Popularity is the signal | frequency |
| Memory bound, a few columns | binary |

## Gotchas

- Fit the encoder on train only, inside a `Pipeline`, so every CV fold refits it. Encoding before the split leaks.
- `get_dummies` on train and test separately gives different columns; align or use a stateful encoder.
- `handle_unknown="ignore"` makes unseen levels an all-zero row, which looks exactly like a dropped level. Know which one you are seeing.
- One-hot + centering (e.g. `StandardScaler(with_mean=True)`) densifies the matrix; use `with_mean=False` or a scaler that handles sparse input.
- Target encoding without out-of-fold means is the most common silent leak in tabular ML; the train score going up is the symptom, not the proof.
- High cardinality plus one-hot also means a huge number of parameters; check `min_frequency`/`max_categories` grouping in `OneHotEncoder`.

## Sources

- sklearn preprocessing guide: https://scikit-learn.org/stable/modules/preprocessing.html
- sklearn OneHotEncoder: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
- sklearn OrdinalEncoder: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html
- sklearn TargetEncoder: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html
- sklearn target-encoder cross-validation example: https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html
- sklearn FeatureHasher: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.FeatureHasher.html
- pandas get_dummies: https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html
- SciPy csr_matrix: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html
- category_encoders binary: https://contrib.scikit-learn.org/category_encoders/binary.html
- category_encoders target: https://contrib.scikit-learn.org/category_encoders/targetencoder.html
- CatBoost categorical features: https://catboost.ai/docs/concepts/algorithm-main-stages_cat-to-numberic.html
- CatBoost paper: https://arxiv.org/abs/1706.09516
- Pargent et al. 2022: https://link.springer.com/article/10.1007/s00180-022-01207-6
- Wikipedia one-hot: https://en.wikipedia.org/wiki/One-hot
- Wikipedia sparse matrix: https://en.wikipedia.org/wiki/Sparse_matrix
- Wikipedia dummy variable: https://en.wikipedia.org/wiki/Dummy_variable_(statistics)
- Wikipedia feature hashing: https://en.wikipedia.org/wiki/Feature_hashing
