# 13. Feature extraction, datasets, inspection and config

> Scope: `sklearn/feature_extraction/`, `sklearn/datasets/`, `sklearn/inspection/`, `sklearn/_config.py`. Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart LR
    A["raw input"] --> B{"kind"}
    B -->|"text"| C["CountVectorizer -> vocabulary + counts"]
    C --> D["TfidfTransformer: tf * idf, normalize"]
    B -->|"dict / JSON"| E["DictVectorizer"]
    B -->|"hashed"| F["HashingVectorizer (no vocabulary)"]
    B -->|"images"| G["extract_patches_2d"]
    H["toy / remote data"] --> I["load_iris, load_digits, fetch_openml"]
    I --> J["Bunch"]
    K["fitted model + data"] --> L["permutation_importance, partial_dependence"]
    N["global state"] --> O["get_config / set_config / config_context"]
```

This section covers the edges of the library: where data comes from, how raw text becomes
numbers, how a fitted model is inspected, and the global configuration that many other
modules read.

## What this part does

- **`feature_extraction/`**: turns raw objects into numeric matrices:
  - `text.py`: `CountVectorizer`, `TfidfTransformer`, `TfidfVectorizer`,
    `HashingVectorizer`;
  - `_dict_vectorizer.py`: `DictVectorizer`;
  - `_hash.py` + `_hashing_fast.pyx`: `FeatureHasher`;
  - `image.py`: `img_to_graph`, `grid_to_graph`, `extract_patches_2d`,
    `reconstruct_from_patches_2d`, `PatchExtractor`.
- **`datasets/`**: `load_*` functions (iris, digits, wine, breast cancer, diabetes,
  linnerud, sample images), `fetch_*` functions (`fetch_openml`, `fetch_california_housing`,
  `fetch_20newsgroups`, `fetch_lfw_*`), `make_*` generators, and Bunch-based access.
- **`inspection/`**: `permutation_importance`, `partial_dependence`,
  `PartialDependenceDisplay`, `DecisionBoundaryDisplay`.
- **`_config.py`**: `get_config`, `set_config`, `config_context`.

**Inputs:** documents, dicts, images, filenames, URLs, a fitted estimator + data.

**Outputs:** sparse count matrices, `Bunch` objects with `data` and `target`,
importance arrays, partial dependence grids, a thread-local config dict.

## File map

| Path | What it does |
|---|---|
| `feature_extraction/text.py` | The `_VectorizerMixin` (preprocess/tokenize/ngrams), the vectorizers, TF-IDF (2126 lines). |
| `feature_extraction/_dict_vectorizer.py` | `DictVectorizer`: list of feature dicts → matrix. |
| `feature_extraction/_hash.py`, `_hashing_fast.pyx` | `FeatureHasher`: murmurhash-based hashing trick. |
| `feature_extraction/image.py` | Pixel graph and patch extraction. |
| `datasets/_base.py` | `load_*`, `load_files`, `_fetch_remote`, `get_data_home`, `Bunch` helpers. |
| `datasets/_openml.py` | `fetch_openml`: OpenML REST API, ARFF parsing, disk cache. |
| `datasets/_samples_generator.py` | `make_classification`, `make_regression`, `make_blobs`, ... |
| `inspection/_permutation_importance.py` | `permutation_importance`, `_calculate_permutation_scores`. |
| `inspection/_partial_dependence.py` | `partial_dependence`, `_grid_from_X`, recursion and brute methods. |
| `_config.py` | Thread-local configuration. |
| `exceptions.py` | Warning and error classes used everywhere. |

## How it works, step by step

### 1. Text: analyzer first, vocabulary second

`CountVectorizer.fit_transform`:
1. `_check_vocabulary()` and `_validate_params()`.
2. `self._count_vocab(raw_documents, fixed_vocab=False)`:
   - `vocabulary = defaultdict()` with `default_factory = __len__`: a new token
     automatically gets the next integer id;
   - `analyze = self.build_analyzer()`;
   - for each document, count each emitted feature in `feature_counter`;
   - append to `j_indices`, `values` and `indptr` (CSR arrays);
   - build `scipy.sparse.csr_array((values, j_indices, indptr),
     shape=(n_docs, len(vocabulary)))`.
3. Then `_sort_features`, `_limit_features` (`max_df`, `min_df`, `max_features`)
   drop rare and common tokens and renumber.

`build_analyzer` composes three stages:
- `build_preprocessor`: decode bytes, strip accents, lowercase;
- `build_tokenizer`: a regex (`token_pattern` by default) or a custom callable;
- n-grams (`_word_ngrams`, `_char_ngrams`, `_char_wb_ngrams`), with stop-word removal.

```mermaid
flowchart LR
    A["raw document"] --> B["decode: bytes -> str"]
    B --> C["preprocess: strip accents, lowercase"]
    C --> D["tokenize: regex or callable"]
    D --> E["remove stop words"]
    E --> F["ngrams: word, char or char_wb"]
    F --> G["tokens"]
    G --> H["vocabulary[token] -> column id"]
    H --> I["count per document"]
    I --> J["CSR matrix (n_docs, n_vocab)"]
    J --> K["prune: max_df, min_df, max_features"]
    K --> L["TF-IDF: tf * idf, normalize"]
```

`TfidfTransformer.fit` computes `df_` per token (count of documents containing it) with
`_document_frequency(X)`, then `idf_ = log((1 + n) / (1 + df)) + 1` (`smooth_idf=True`).
`transform`:
- `tf = X` (or `1 + log(X)` when `sublinear_tf=True`);
- `X = tf * idf_`;
- `normalize(X, norm="l2")` (or `l1`/None).

`TfidfVectorizer(CountVectorizer)` overrides `fit_transform`: counts, then
`self._tfidf.fit_transform(X)`, keeping a `TfidfTransformer` in `_tfidf`.

`HashingVectorizer` has no vocabulary: each token goes through `murmurhash3` and
`index = abs(hash) % n_features`, with the sign from the hash. It has constant memory
and supports `partial_fit`/streaming, but cannot invert or explain features.

`DictVectorizer`: takes a list of `{feature_name: value}` dicts, string values become
one-hot columns (`"color=red"`), numeric values become one column, and returns CSR.

### 2. Datasets: local files or a cached download

- `get_data_home` returns `$SCIKIT_LEARN_DATA` or `~/scikit_learn_data`.
- `load_iris` and friends read packaged text/CSV files (`load_descr`, `np.loadtxt`),
  returning a `Bunch` with `data`, `target`, `feature_names`, `DESCR`.
- `_fetch_remote(remote, dirname)` downloads with `urllib`, checks the SHA256
  (`_sha256`), retries (`n_retries`, `delay`), and writes into the data home.
- `fetch_openml` calls the OpenML REST API (`_get_json_content_from_openml_api`),
  reads the ARFF response (`_load_arff_response`), builds a DataFrame, separates the
  target columns (`_verify_target_data_type`), and caches both the JSON and the data
  on disk. `parser="auto"` chooses between the Pandas and LIAC-ARFF parsers.

### 3. Inspection: what the model really uses

`permutation_importance(estimator, X, y, scoring, n_repeats)`:
1. `baseline_score = scorer(estimator, X, y)`.
2. For each column `i` (in parallel over columns):
   - copy `X`, shuffle column `i` (`rng.permutation`), score again;
   - `importances[i, r] = baseline - permuted` for each repeat `r`.
3. Return `Bunch(importances_mean, importances_std, importances)` of shape
   `(n_features, n_repeats)`.
A high value means the model depends on that feature: shuffling it hurts the score.

`partial_dependence(estimator, X, features)`:
- `_grid_from_X`: for each chosen feature, a grid of `grid_resolution` values
  between the `percentiles` of the data (or `custom_values`);
- `"recursion"` method (`_partial_dependence_recursion`): for tree ensembles, a fast
  traversal that accumulates each leaf's contribution weighted by its sample count;
- `"brute"` method (`_partial_dependence_brute`): for any estimator, set the feature
  to each grid value for all rows, predict, and average.
The result is `Bunch(average, grid_values)` and `PartialDependenceDisplay` draws it.

### 4. Configuration: thread-local state

`_config.py` keeps one dict per thread (`_get_threadlocal_config`). `get_config()`
returns it, `set_config(**kwargs)` changes keys such as `assume_finite`,
`working_memory`, `transform_output`, `enable_metadata_routing`,
`skip_parameter_validation`, and `config_context(**kwargs)` is a context manager
that restores the old values on exit.

```python
threadlocal = threading.local()
def _get_threadlocal_config():
    if not hasattr(threadlocal, "sklearn_config"):
        threadlocal.sklearn_config = GLOBAL_DEFAULT_CONFIG.copy()
    return threadlocal.sklearn_config
```

That is why two threads can have different settings, and why `with config_context(...)`
is safe inside `_fit_context` (§01).

## Key data structures

| Name | Main fields | Meaning |
|---|---|---|
| `CountVectorizer` | `vocabulary_`, `fixed_vocabulary_`, `stop_words_`, `ngram_range`, `analyzer`, `max_df`, `min_df`, `max_features` | Token to column map and options. |
| `TfidfTransformer` | `idf_`, `n_features_in_`, `smooth_idf`, `sublinear_tf`, `norm`, `use_idf` | Learned IDF weights. |
| `HashingVectorizer` | `n_features`, `alternate_sign`, `analyzer` | Stateless hashing. |
| `DictVectorizer` | `feature_names_`, `vocabulary_` | Feature name to column. |
| `Bunch` | attribute access to a dict (`data`, `target`, `DESCR`, `feature_names`) | Dataset container. |
| `Bunch` (inspection result) | `importances`, `importances_mean`, `importances_std` | Output of `permutation_importance`. |
| Config dict | `assume_finite`, `working_memory`, `display`, `transform_output`, `enable_metadata_routing`, `skip_parameter_validation`, `array_api_dispatch`, `sparse_interface` | Process/thread settings. |

## Pseudocode

Simplified `CountVectorizer._count_vocab`:

```python
def _count_vocab(self, raw_documents, fixed_vocab):
    vocab = self.vocabulary_ if fixed_vocab else defaultdict()
    if not fixed_vocab:
        vocab.default_factory = vocab.__len__        # new token -> next int
    analyze = self.build_analyzer()
    j_indices, values, indptr = [], [], [0]
    for doc in raw_documents:
        counts = {}
        for token in analyze(doc):
            if token in vocab:
                idx = vocab[token]
                counts[idx] = counts.get(idx, 0) + 1
        j_indices.extend(counts)
        values.extend(counts.values())
        indptr.append(len(j_indices))
    return dict(vocab), csr_array((values, j_indices, indptr),
                                 shape=(n_docs, len(vocab)))
```

Simplified `permutation_importance`:

```python
def permutation_importance(estimator, X, y, scoring=None, n_repeats=5, random_state=None):
    scorer = check_scoring(estimator, scoring)
    baseline = scorer(estimator, X, y)
    result = zeros((X.shape[1], n_repeats))
    for i in range(X.shape[1]):
        for r in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, i] = rng.permutation(X[:, i])
            result[i, r] = baseline - scorer(estimator, X_perm, y)
    return Bunch(importances=result,
                 importances_mean=result.mean(axis=1),
                 importances_std=result.std(axis=1))
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `ngram_range`, `analyzer`, `token_pattern`, `stop_words` | text vectorizers | What counts as a feature. |
| `max_df`, `min_df`, `max_features`, `vocabulary` | `CountVectorizer` | Vocabulary pruning or fixing. |
| `norm`, `use_idf`, `smooth_idf`, `sublinear_tf` | TF-IDF | Weighting and normalization. |
| `n_features`, `binary`, `alternate_sign` | `HashingVectorizer` | Hash size and sign. |
| `data_home`, `n_retries`, `delay` | dataset fetchers | Cache folder and network behaviour. |
| `parser`, `as_frame`, `return_X_y` | `fetch_openml` | ARFF parser and return type. |
| `n_repeats`, `max_samples`, `scoring` | `permutation_importance` | Cost and precision. |
| `grid_resolution`, `percentiles`, `method`, `kind` | `partial_dependence` | Grid and computation method. |
| `assume_finite`, `working_memory`, `transform_output`, `enable_metadata_routing`, `skip_parameter_validation` | `set_config` | Global behaviour. |

## How it connects

- **Estimator API (§01):** `_fit_context` reads the config; vectorizers are transformers with `get_feature_names_out`.
- **Validation (§02):** the vectorizers produce arrays that `check_array` accepts; `_config` controls finite checks.
- **Pipelines (§03):** `ColumnTransformer` + `TfidfVectorizer` is the standard text pipeline; `DictVectorizer` handles mixed JSON.
- **Model selection (§05):** `permutation_importance` and partial dependence are often run after a search.
- **Trees and ensembles (§07, §08):** the recursion-based partial dependence is specific to them.
- **Metrics (§12):** permutation importance uses the same scorer layer.
- **Decomposition (§10):** `TruncatedSVD` on the TF-IDF matrix is LSA.

## Not confirmed

- The exact ARFF parser internals of `fetch_openml` were not read line by line; the caching and API flow is what is described.
