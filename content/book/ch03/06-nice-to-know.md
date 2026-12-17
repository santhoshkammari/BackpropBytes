# Nice to Know

## Idea
Ten production data topics to recognize: leakage, imbalance, data versioning, feature stores, synthetic data, lakehouses, privacy law and data contracts. Know why each one matters.

## Picture
```mermaid
flowchart TD
  A["Nice to know:<br/>data in production"] --> B["Data leakage"]
  A --> C["Imbalanced datasets"]
  A --> D["DVC data versioning"]
  A --> E["Feature stores"]
  A --> F["Synthetic data"]
  A --> G["Tabular augmentation"]
  A --> H["Delta Lake and lakehouse"]
  A --> I["GDPR, CCPA, HIPAA"]
  A --> J["Differential privacy"]
  A --> K["Data catalogs and contracts"]
```

These topics feel like "infrastructure stuff" or "compliance stuff" — until model trains on wrong dataset version, train/serve features mismatch, or GDPR erasure request hits data baked into model weights. Each exists because someone got burned hard enough to build tool, framework, or law around it.

No need to master these now. When they show up, recognize them. Know why they matter.

## The Topics

### Data Leakage — The Silent Killer

Data leakage = one of most dangerous failures in machine learning pipeline. Danger: everything looks great until deployment. Validation metrics shine. Cross-validation scores shine. Then production starts and model guesses randomly. Cause: information from future, test set, or target itself leaked into training features.

Three leakage types trip up even experienced engineers. **Target leakage**: feature comes from target variable — like "account\_closed" when predicting churn. Model does not learn churn; model reads flag that exists only after event. **Temporal leakage**: random split on time-series instead of chronological split. Model peeks at tomorrow to predict today. **Group leakage**: same entity (patient, user, device) appears in training and test sets. Model memorizes entity quirks, not generalizable patterns.

Fix not complicated. Need discipline. Use chronological splits for time-related data. Use `GroupKFold` when entities repeat. Fit scalers and encoders only on training data — never full dataset. Distrust metrics that look too good. Easy to compute rolling mean across whole dataset before split. Old habits stick.

### Imbalanced Datasets — When 99% Accuracy Means Nothing

Imagine fraud detection model that predicts "not fraud" for every transaction. If only 0.5% of transactions are fraudulent, model gets 99.5% accuracy. Model still useless.

This is imbalanced dataset problem. Shows up constantly in production ML: fraud detection, medical diagnosis, rare event prediction, manufacturing defect classification. Big question: resample or adjust weights?

Two mainstream approaches. **Class weights** make model penalize minority-class mistakes more during training. Most frameworks support this with one parameter — `class_weight='balanced'` in scikit-learn, `scale_pos_weight` in XGBoost. No data modification. No extra pipeline complexity. Low overfitting risk. **SMOTE** (Synthetic Minority Over-sampling Technique) generates synthetic minority samples by interpolating between existing ones. More involved. Higher overfitting risk. Synthetic points may not match reality.

In production, teams usually start with class weights. SMOTE comes second when weights fail. Hard rule: if you use SMOTE, apply it only to training set. Never to validation or test. Also, ignore accuracy. Precision, recall, F1, and AUC-ROC tell you something useful when classes are skewed.

### DVC — Version Control for Data

Git tracks code well. Commit 40GB image dataset and Git refuses, or repository performance breaks. That is where **DVC** (Data Version Control) helps. It stores content hashes in small `.dvc` pointer files — those go into Git — while actual data lives in remote storage like S3, GCS, or Azure Blob.

Workflow looks like this: run `dvc add data/training_images/`. That creates pointer file. Commit pointer to Git. Push actual data to remote storage with `dvc push`. Now switching dataset versions feels like switching Git branches — `git checkout v2 && dvc pull` and you get exact data used to train model v2.

Most teams skip DVC until question hits: "which data did model v2.3 train on?" Nobody answers with confidence. Then DVC gets adopted. Nearby tool worth knowing: **MLflow**'s data tracking, which logs dataset references with experiment runs. Less rigorous than DVC for real version control, but smooth if you already track experiments with MLflow.

### Feature Stores — Solving Train/Serve Skew

Here is problem that hides until it costs weeks of debugging. During training, features come from batch job — maybe Spark pipeline computing rolling averages, user activity counts, time-since-last-event. During inference, same features get recomputed in real time, in different codebase. Then implementations slowly diverge. Windowing logic differs here. Null handling differs there. Production performance drops, and nobody knows why.

**Feature store** (Feast, Tecton, Hopsworks) solves this by serving precomputed features consistently to training and inference. Compute once. Serve everywhere. Same feature vector used in training row is same one model sees at prediction time.

When do you need one? Most teams do not — not until five or more production models share overlapping features, or train/serve parity becomes real pain. Small team with one or two models often does fine with well-tested Python module imported by training pipeline and serving endpoint. Feature stores solve scaling problems, not starting problems.

### Synthetic Data — Manufacturing What You Can't Collect

Sometimes real data is scarce, expensive to label, or legally untouchable. Medical records you cannot share. Financial transactions too sensitive to export. New product category with no historical data. Synthetic data generation tries to solve this by creating fake-but-statistically-plausible data.

Tooling is useful now. **Faker** generates realistic names, addresses, phone numbers — good for populating test databases. For statistically faithful tabular data, **SDV** (Synthetic Data Vault) offers models like **CTGAN** and **GaussianCopula** that learn joint distributions and correlations in real data, then sample new rows that preserve those patterns. For images, GANs and diffusion models have done this for years.

But here is fundamental limitation: synthetic data only captures patterns already present in real data. It cannot invent unseen edge cases. It cannot generate weird outlier that crashes pipeline on Tuesday morning. Synthetic data is mirror, not crystal ball. Teams that rely on it too much get blindsided when production data looks nothing like generator output.

### Tabular Data Augmentation — Why It's Harder Than Images

With images, augmentation is intuitive. Flip horizontally, rotate 15 degrees, adjust brightness — augmented image stays valid. With tabular data, no free lunch. You cannot "rotate" row of features. Each column has its own semantics, scale, and relationship to every other column.

Still, few techniques help. **Mixup** takes two training samples and creates new one by interpolating features and label — if sample A has label 0.0 and sample B has label 1.0, mixed sample might have label 0.3 with features that are 70% A and 30% B. This promotes smoother decision boundaries and helps generalization. Catch: you cannot mix categorical features arithmetically. What is 70% "red" and 30% "blue"? Exactly. For categoricals, pick one or encode them first.

**Feature noise** (also called jittering) adds small Gaussian noise to continuous features — perturbing each value slightly to create "nearby" sample. Keep noise proportional to each feature's natural variance, or you generate physically impossible data points. **Row dropout** randomly masks some features to zero, simulating missing data and forcing model to handle incomplete inputs.

None of these match image augmentation power. But when data is scarce and everything else failed, they can squeeze out few more performance points. Always validate on untouched real data to make sure augmentation helps.

### Delta Lake and the Lakehouse Pattern

**Delta Lake** adds ACID transactions and time travel to data lakes — usually Parquet files on S3 with no guarantees on consistency or versioning. With Delta Lake, you can query data as it existed at any point in time: `df = spark.read.format("delta").option("timestampAsOf", "2024-01-15").load(path)`. Failed writes do not corrupt data. Concurrent reads and writes do not step on each other.

**Lakehouse** pattern combines flexibility of data lake (store anything, any format, cheaply) with reliability of data warehouse (transactions, schema enforcement, query optimization). It has become default architecture for organizations that outgrow simple Parquet-on-S3 but do not want warehouse prices for everything. If someone mentions "medallion architecture" — bronze, silver, gold layers — that is lakehouse vocabulary.

### Privacy Regulations — GDPR, CCPA, HIPAA

As ML engineer, you probably did not enter field to read legal documents. But these three acronyms find you eventually. Better to understand what they mean for pipelines before hard lesson arrives.

**GDPR** (EU) established right to erasure — users can demand data deletion. If that data already trained model, weights might still encode it. This reality created **machine unlearning**: techniques to "remove" one training example's influence from model weights without retraining from scratch. Still active research area. Not solved problem.

**CCPA** (California) grants similar rights with broader definition of "sale" that can include sharing data with model providers. **HIPAA** (US healthcare) requires de-identification by removing 18 specific identifiers under Safe Harbor method, or by getting statistician certification that re-identification risk is sufficiently low.

Practical impact on daily work boils down to three principles: **data minimization** — collect only what model needs, not everything available. **Purpose limitation** — fraud detection training data cannot quietly become marketing data without fresh consent. **data lineage** — track which records went into which training runs, because erasure requests mean you must know which models are affected.

### Differential Privacy — The Privacy/Utility Tradeoff

Differential privacy provides mathematical guarantees that no individual record can be extracted from query results or model outputs. Mechanism is simple in principle: add carefully calibrated noise so presence or absence of one record does not meaningfully change output. Apple uses it for keyboard statistics. Google uses it for Chrome browsing data.

For ML training, implementation is **DP-SGD** — differentially private stochastic gradient descent. It clips per-sample gradients (so no single example can dominate update) and adds noise. It works. But it costs accuracy. Typical degradation is 5-15%, which is large when every percentage point matters. Tradeoff is real and unavoidable: more privacy guarantees mean more noise, which means less model accuracy. Active research tries to shrink gap, but this is still frontier territory.

### Data Catalogs and Contracts

Once organization has 50+ datasets and multiple ML teams, predictable problem appears: nobody knows what data already exists. Team A spends two weeks building feature that Team B computed six months ago. Team C's model breaks silently because upstream table changed schema without warning.

**Data catalog** (DataHub, Amundsen, OpenMetadata) makes datasets discoverable — searchable metadata with lineage graphs, ownership information, and documentation. Think of it as search engine for company data.

**Data contract** is formal, machine-readable agreement between data producer and consumer about schema, freshness, and quality guarantees. Tools like **Great Expectations** and **Pandera** let you encode these contracts as validation rules that run automatically. When upstream schema changes, contract fails loudly instead of letting corrupted data flow into training pipeline. In **data mesh** architecture, where domain teams own their own data products, contracts keep whole system working.

Small team usually does not need either one. But when complaints start — "where does this feature come from?" or "why did model performance drop last Tuesday?" — catalogs and contracts start to matter.

## Why This Section Exists

No need to master these topics today. But each one has derailed production ML system or torpedoed interview at some point. When colleague mentions DVC, compliance officer asks about GDPR, or interviewer probes for data leakage — you will know topic. More important, you will know why it matters. That recognition, and instinct to dig deeper when moment comes, is whole point.

## Recall
1. What are the three leakage types listed here?
2. For imbalanced data, do teams usually start with class weights or SMOTE?
3. How does DVC version data without storing it in Git?
4. What problem does a feature store solve, and when do you need one?
5. What is the main limit of synthetic data?
6. What does DP-SGD do and what does it cost?

<details><summary>Answers</summary>

1. Target leakage, temporal leakage and group leakage.
2. Class weights first; SMOTE comes second when weights fail, and only on the training set.
3. Small .dvc pointer files with content hashes go into Git; the actual data lives in remote storage (S3, GCS, Azure Blob) and moves with dvc push and dvc pull.
4. Train/serve skew: it serves the same precomputed features to training and inference. Most teams need one only when five or more production models share features or parity becomes real pain.
5. It only captures patterns already present in real data and cannot invent unseen edge cases: a mirror, not a crystal ball.
6. It clips per-sample gradients and adds noise. Typical accuracy degradation is 5-15%.

</details>

## Related on BackpropBytes
- [188 — Point-in-time feature extraction](../topics/188-point-in-time-feature-extraction.html)
- [165 — ⊕ DuckDB — in-process SQL over DataFrames/Parquet](../topics/165-duckdb-in-process-sql.html)
- [12 MLOps](../parts/12-mlops.html)
