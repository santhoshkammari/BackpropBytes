# 450 — Versioning Data Like Code

**Part:** 12 MLOps > Data Foundations
**Status:** done

## The problem: `training_data_final_v3_FINAL.parquet`

Code has Git. Data usually has a shared drive, a pile of dated filenames, and a Slack message saying "use the one from Tuesday". That works until a model that scored 0.94 last quarter scores 0.88 today and nobody can answer the only question that matters: **did the model change, or did the data change?**

A trained model is a function of at least four inputs:

```
model = f(code, data, hyperparameters, environment)
```

Git pins three of them well. Data is the missing input, and it is often the one that moves most. "Versioning data like code" means giving data the same primitives engineers already expect: a stable identity, a history, a diff, checkout, branches, review, merge and rollback.

Two very different tools are usually filed under this idea:

- **DVC** (Data Version Control): Git metadata for datasets and ML pipelines, with the bytes in a remote such as S3.
- **lakeFS**: Git-style branching over an entire object-storage data lake, without copying the lake.

They are complementary, and since November 2025 they share one steward.

## What a data version actually is

A version is not a filename and not a path. Paths get overwritten. A version needs an identity that resolves to exact bytes.

There are three common identity strategies:

| Strategy | Identity is | Good at | Fails when |
|---|---|---|---|
| Content hash | digest of the bytes (MD5, SHA-256) | proving two datasets are byte-identical | data is huge and rewritten often |
| Snapshot ID | a catalog's immutable table snapshot | large analytical tables, time travel | snapshots are expired or vacuumed |
| Recipe | inputs + deterministic code + params | rebuilding variants of derived data | an input, dependency or environment disappears |

Real systems combine them. DVC uses content hashes plus a Git commit (the recipe: pipeline stages, params, code). lakeFS uses immutable object identities plus commits and branches. Delta Lake and Iceberg use snapshots with time travel.

For a training run to be reproducible, a manifest should pin every input:

```yaml
run_manifest:
  code_commit:   git:7f3a9c1
  environment:   docker@sha256:5d41402a...
  train_data:    dvc://data/train@md5:a1b2c3...
  val_data:      dvc://data/val@md5:d4e5f6...
  params:        params.yaml@git:7f3a9c1
  seed:          1337
```

The seed belongs in there too. Shuffling, augmentation, dropout and weight init are all stochastic.

## The running example: an end-to-end NLP spam detector

Use the classic SMS Spam Collection as the data problem: 5,574 English SMS messages, of which 747 are spam (13.4%) and 4,827 are ham (86.6%). It is public, small enough to run anywhere, and imbalanced enough to teach the right lesson about metrics. It was donated to UCI in 2012 and introduced by Almeida, Gómez Hidalgo and Yamakami in 2011.

A production-shaped pipeline has four stages, each producing an artifact:

```
raw SMS ──ingest──▶ ingested ──validate──▶ validated ──preprocess──▶ features ──train──▶ model + metrics
```

| Stage | Input | Output | Typical failure | What to version |
|---|---|---|---|---|
| Ingestion | source dump/API | `data/raw/sms.csv` | source changed silently; duplicate rows | raw file hash, source URI, row count |
| Validation | raw | `data/validated.parquet` | bad labels, empty text, schema drift, train/test leakage | schema, checks, pass/fail report |
| Pre-processing | validated | `data/features.npz` | vectorizer fit on test data; stopword list changed | code, params, fitted vectorizer |
| Training | features | `models/model.pkl`, `metrics.json` | class imbalance hides bad recall; nondeterminism | code, params, seed, model hash, metrics |

The validation gate is what makes the rest safe. For spam data, cheap checks catch most disasters:

- label domain is exactly `{ham, spam}`;
- no empty or whitespace-only messages;
- no exact duplicates across train/test;
- spam share stays inside an expected band (say 10–20%);
- text length distribution is not wildly different from the last accepted batch.

Tools: **Great Expectations** (declarative expectation suites and checkpoints), **TensorFlow Data Validation** (schema inference, skew and drift), **Pandera** (inline DataFrame schemas in Python). Use one; the point is that a failed check stops the DAG before training.

Pre-processing is where leakage lives. Fit the TF-IDF vocabulary on the training split only, then transform validation and test. A pipeline that fits on all rows makes the test score optimistic and unreproducible.

Training a baseline is deliberately boring: TF-IDF plus Multinomial Naive Bayes gets roughly 98% accuracy on this dataset in published experiments. That number is exactly why accuracy is a bad headline metric here: a model that always says "ham" already scores 86.6%. Watch spam recall and F1, and keep the confusion matrix as a versioned metric.

## `dvc.yaml`: the pipeline as code

DVC's pipeline layer turns the four stages into a DAG with declared inputs and outputs:

```yaml
stages:
  ingest:
    cmd: python src/ingest.py data/raw data/ingested
    deps:
      - src/ingest.py
      - data/raw
    outs:
      - data/ingested
  validate:
    cmd: python src/validate.py data/ingested data/validated
    deps:
      - src/validate.py
      - data/ingested
    outs:
      - data/validated
  preprocess:
    cmd: python src/preprocess.py data/validated data/features
    deps:
      - src/preprocess.py
      - data/validated
    params:
      - preprocess.max_features
      - preprocess.ngrams
    outs:
      - data/features
  train:
    cmd: python src/train.py data/features models/model.pkl
    deps:
      - src/train.py
      - data/features
    params:
      - train.alpha
    outs:
      - models/model.pkl
    metrics:
      - metrics.json:
          cache: false
```

`dvc repro` walks this graph and reruns only stages whose command, dependencies or tracked params changed. Change `preprocess.py` and DVC reruns `preprocess` and then `train`; `ingest` and `validate` are skipped. Change nothing and it skips everything. `dvc dag` prints the graph; `dvc exp run` runs it as a tracked experiment; `dvc metrics diff` compares results across commits or experiments.

After a run, `dvc.lock` records the exact hash of every dependency, parameter value and output. Commit `dvc.yaml`, `dvc.lock`, the code and `params.yaml` together and one Git commit pins the whole pipeline state. That is the data equivalent of a lockfile.

## DVC's storage model

DVC is deliberately small:

1. `dvc add data/raw` hashes the file or directory and moves the content into `.dvc/cache`.
2. It writes `.dvc` metadata (`md5`, `size`, `nfiles`, `path`) and adds the data path to `.gitignore`.
3. `git add data/raw.dvc && git commit` versions the pointer.
4. `dvc push` copies cached blobs to the configured remote.
5. On another machine: `git checkout <commit> && dvc checkout` (or `dvc pull`) restores exact bytes.

The cache is content-addressed. A 32-character MD5 becomes a two-level path:

```
.dvc/cache/files/md5/ec/1d2935f811b77cc49b031b999cbf17
```

A directory is stored as its files plus a `.dir` manifest that lists each file's hash and relative path. Because the hash is derived from content, two identical files cost one copy, and one changed byte creates a new object.

DVC does **not** version data by itself. It manages metadata; Git provides the history, branches and tags. That is why `git checkout v1` followed by `dvc checkout` works: Git moves the pointer, DVC moves the bytes.

## AWS S3 as the DVC remote

S3 is the common remote because it is cheap, durable and already where the data lake lives.

```bash
dvc remote add -d storage s3://bitebridge-dvc-store
dvc remote modify storage region us-east-1

# credentials: either the AWS CLI config, or explicit local config
dvc remote modify --local storage access_key_id     "$AWS_ACCESS_KEY_ID"
dvc remote modify --local storage secret_access_key "$AWS_SECRET_ACCESS_KEY"

dvc push
dvc pull
```

The IAM user or role needs `s3:ListBucket`, `s3:GetObject`, `s3:PutObject` and `s3:DeleteObject` on the bucket and its objects. The `--local` flag writes to `.dvc/config.local`, which Git ignores; never put keys in `.dvc/config`.

Operational notes:

- The remote is a dumb object store: DVC does not need S3 versioning, but bucket versioning + lifecycle rules are a good backstop against accidental deletes.
- `dvc gc -c` removes unreferenced cache objects; without a policy the bucket grows forever.
- The remote is the source of truth for bytes. A `git clone` without `dvc pull` is not a reproducible project.
- For MinIO or other S3-compatible stores, add `endpointurl` and maybe `use_ssl false`.

## lakeFS: Git over the whole lake

DVC versions individual files and pipeline outputs. lakeFS versions an entire data lake as one repository.

Treeverse was founded in **2020** by Oz Katz and Einat Orr, after years of running a seven-petabyte S3 data lake where the recurring wish was "Git over object storage". The first lakeFS release was August 2020. The model is familiar:

- **Repository** — a namespace over an object-store bucket.
- **Branch** — a mutable pointer to a commit plus staged changes.
- **Commit** — an immutable snapshot of the whole repository.
- **Tag** — a readable name for a commit.
- **Merge** — a three-way merge of branch contents, producing a new commit.
- **Revert / cherry-pick** — undo or move changes like Git.

Paths look like `lakefs://spam-pipeline/main/data/validated.parquet`. The `main` ref can be a branch, tag, or expression like `main~2`.

The key trick is **zero-copy branching**. A branch is metadata: a pointer to a commit plus uncommitted entries. Creating a branch over a petabyte lake copies no objects. Uploads get new immutable physical addresses under the storage namespace; commits map logical paths to those physical objects. Unchanged objects are shared by every branch and commit. Mutable metadata (branch pointers, staging) lives in a key-value store (PostgreSQL or DynamoDB); commit contents are immutable SSTable-like "Graveler" ranges in the object store.

lakeFS also exposes an S3 gateway, so Spark, DuckDB, Trino or a plain `aws s3 cp` can read and write branches as if they were buckets. That is how an existing pipeline adopts versioning without a rewrite.

For the spam pipeline, the workflow looks like:

```bash
lakectl branch create lakefs://spam-pipeline/new-rules \
  --source lakefs://spam-pipeline/main
# pipeline writes validated data + features to the new-rules branch
lakectl commit lakefs://spam-pipeline/new-rules -m "new validation rules, 5.2k rows kept"
lakectl merge  lakefs://spam-pipeline/new-rules lakefs://spam-pipeline/main
```

Production keeps reading `main`. Experiments and backfills happen on branches. A merge is atomic: consumers never see half-written data.

Two features make it more than "Git stickers":

- **Hooks** — pre-commit, pre-merge, post-merge and others run Lua, webhooks or Airflow DAGs. A failing pre-merge hook blocks bad data from reaching production. That is the validation gate, enforced at the storage layer.
- **Garbage collection** — objects are immutable and kept until no branch references them and a retention period passes. Without GC, versioning is a storage leak; with GC, time travel has a horizon. Object lifecycle, branch lifecycle and GC are the three knobs.

## The 2025 consolidation

On **18 November 2025**, lakeFS announced it had acquired the DVC open-source project from Iterative.ai. DVC stays an independent open-source project under its own brand and website; lakeFS takes over stewardship and development. The stated logic: DVC for individual data scientists and small teams, lakeFS for enterprise-scale data infrastructure, with a growth path between them. Iterative had shifted focus toward DataChain and multimodal AI. There are no breaking changes to DVC commands or workflows.

That makes the lineage of this topic unusually tidy:

```
DVC (2017, Dmitry Petrov/Iterative) ─┐
                                    ├─▶ lakeFS stewardship (Nov 2025)
lakeFS (2020, Treeverse) ────────────┘
```

## Choosing between the approaches

| Tool | Unit versioned | Where bytes live | Branch/merge of data | Sweet spot |
|---|---|---|---|---|
| Git LFS | large file | LFS server or Git host | Git branches only | a few big binaries next to code |
| DVC | file/dir + pipeline stage | any remote (S3, GCS, SSH, ...) | Git branches; no content merge | ML projects, reproducible pipelines, small-to-medium data |
| lakeFS | whole repository | underlying object store | yes, zero-copy branches and merges | data lakes, many writers, isolated environments, promotion gates |
| Delta Lake / Iceberg | table snapshot | lakehouse storage | table branches/tags (limited) | analytical tables and time travel |

Rules of thumb:

- Just need big files out of Git? Git LFS.
- Need to reproduce a training run and its stages? DVC.
- Need isolation and atomic promotion for a whole lake? lakeFS.
- Need SQL time travel on one table? Delta/Iceberg.

## Failure modes and habits that save you

- **Unpinned reads.** Training against a live table or query is a reproducibility trap. Materialize a snapshot, then train.
- **Moving splits.** Re-shuffling train/test each run leaks records across the boundary over time. Compute splits once, version them, or assign by stable hash.
- **Forgotten push.** `dvc add` + `git commit` without `dvc push` gives a pointer to nothing. Make `dvc push` part of "done", like `git push`.
- **Secrets in config.** `.dvc/config` is tracked. Use `.dvc/config.local` or env vars.
- **No retention policy.** Every version kept forever is a bill; every version deleted is a reproducibility hole. Decide the horizon.
- **Overclaiming reproducibility.** Be honest: exact rebuild, statistically equivalent, explainable but not rebuildable, or intentionally gone.
- **Versioning only the data.** A dataset hash without the code, params, environment and seed explains nothing. Version the run, not just the file.

## Sources

- DVC docs: data versioning, `.dvc` files, cache and internals, `dvc.yaml`, pipelines, `dvc repro`, `dvc dag`, S3 remote.
  - https://doc.dvc.org/example-scenarios/versioning-data-and-models
  - https://doc.dvc.org/user-guide/project-structure/dvc-files
  - https://doc.dvc.org/user-guide/project-structure/internal-files
  - https://doc.dvc.org/user-guide/project-structure/dvcyaml-files
  - https://doc.dvc.org/user-guide/pipelines/defining-pipelines
  - https://doc.dvc.org/command-reference/repro
  - https://doc.dvc.org/command-reference/dag
  - https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3
- DVC history and the 2025 acquisition:
  - https://dvc.org/blog/dvc-3-years-and-1-0-release/ (first post: 4 May 2017)
  - https://dvc.org/blog/dvc-joins-lakefs-your-questions-answered/
  - https://lakefs.io/media-mentions/lakefs-acquires-dvc-uniting-data-version-control-pioneers/
  - https://en.wikipedia.org/wiki/Data_Version_Control_(software)
- lakeFS:
  - https://docs.lakefs.io/concepts/internals/
  - https://docs.lakefs.io/concepts/architecture/
  - https://docs.lakefs.io/guides/hooks/
  - https://docs.lakefs.io/admin/garbage-collection/
  - https://lakefs.io/about-us/ (founded 2020)
  - https://lakefs.io/blog/lakefs-first-birthday-the-story/ (first release Aug 2020)
  - https://en.wikipedia.org/wiki/LakeFS
- Spam data and models:
  - https://archive.ics.uci.edu/dataset/228/sms+spam+collection (5,574 messages; 747 spam / 4,827 ham)
  - Almeida, Gómez Hidalgo, Yamakami, *Contributions to the study of SMS spam filtering*, ACM DocEng 2011.
  - Example TF-IDF + Multinomial NB results around 98%: https://pdfs.semanticscholar.org/21ad/804f2ab3bcc40b0f942e498a146690972dbc.pdf
- Validation tooling:
  - https://tensorflow.github.io/tfx/guide/tfdv/
  - https://docs.greatexpectations.io/
  - https://pandera.readthedocs.io/
- Table-format time travel:
  - https://docs.databricks.com/aws/en/tables/history
  - https://delta.io/blog/2023-02-01-delta-lake-time-travel/
- Reproducibility framing:
  - https://mlip-cmu.github.io/book/24-versioning-provenance-and-reproducibility.html
