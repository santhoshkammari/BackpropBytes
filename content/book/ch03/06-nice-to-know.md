# Nice to Know

## Idea
Ten production data topics to recognize: leakage, imbalance, data versioning, feature stores, synthetic data, lakehouses, privacy law and data contracts. Know why each one matters.

## Picture
```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Nice to know: data in production; Data leakage; Imbalanced datasets; DVC data versioning; Feature stores; Synthetic data; ...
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

<figure class="dg">
<svg viewBox="0 0 480 212" role="img" aria-label="A grid of 200 transactions with one fraud. A model that always says not fraud scores 199 out of 200, 99.5 percent accuracy, yet catches zero fraud."><title>A grid of 200 transactions with one fraud. A model that always says not fraud scores 199 out of 200, 99.5 percent accuracy, yet catches zero fraud.</title><desc>With 0.5% fraud, always guessing "not fraud" scores 99.5% and catches nothing.</desc>
<text class="h" x="20" y="22">200 transactions, 0.5% fraud</text>
<rect class="bx" x="20" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="36" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="48" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="60" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="72" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="84" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="96" width="9" height="9" rx="1"/>
<rect class="fa" x="176" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="96" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="108" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="120" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="132" width="9" height="9" rx="1"/>
<rect class="bx" x="20" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="32" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="44" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="56" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="68" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="80" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="92" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="104" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="116" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="128" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="140" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="152" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="164" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="176" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="188" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="200" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="212" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="224" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="236" y="144" width="9" height="9" rx="1"/>
<rect class="bx" x="248" y="144" width="9" height="9" rx="1"/>
<text class="s" x="270" y="48">model: always</text>
<text class="s" x="270" y="66">"not fraud"</text>
<text class="s m" x="270" y="100">accuracy</text>
<text class="l ok" x="270" y="122">199/200 = 99.5%</text>
<text class="s m" x="270" y="150">fraud caught</text>
<text class="l wa" x="270" y="172">0 of 1</text>
<text class="s ac" x="20" y="200">use precision, recall, F1, AUC-ROC</text>
</svg>
<figcaption>With 0.5% fraud, always guessing "not fraud" scores 99.5% and catches nothing.</figcaption>
</figure>

This is imbalanced dataset problem. Shows up constantly in production ML: fraud detection, medical diagnosis, rare event prediction, manufacturing defect classification. Big question: resample or adjust weights?

Two mainstream approaches. **Class weights** make model penalize minority-class mistakes more during training. Most frameworks support this with one parameter — `class_weight='balanced'` in scikit-learn, `scale_pos_weight` in XGBoost. No data modification. No extra pipeline complexity. Low overfitting risk. **SMOTE** (Synthetic Minority Over-sampling Technique) generates synthetic minority samples by interpolating between existing ones. More involved. Higher overfitting risk. Synthetic points may not match reality.

In production, teams usually start with class weights. SMOTE comes second when weights fail. Hard rule: if you use SMOTE, apply it only to training set. Never to validation or test. Also, ignore accuracy. Precision, recall, F1, and AUC-ROC tell you something useful when classes are skewed.

### DVC — Version Control for Data

Git tracks code well. Commit 40GB image dataset and Git refuses, or repository performance breaks. That is where **DVC** (Data Version Control) helps. It stores content hashes in small `.dvc` pointer files — those go into Git — while actual data lives in remote storage like S3, GCS, or Azure Blob.

Workflow looks like this: run `dvc add data/training_images/`. That creates pointer file. Commit pointer to Git. Push actual data to remote storage with `dvc push`. Now switching dataset versions feels like switching Git branches — `git checkout v2 && dvc pull` and you get exact data used to train model v2.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Git holds the code and a small .dvc pointer file with a content hash. The large data versions live in remote storage. dvc push uploads data, dvc pull fetches the version the pointer names."><title>Git holds the code and a small .dvc pointer file with a content hash. The large data versions live in remote storage. dvc push uploads data, dvc pull fetches the version the pointer names.</title><desc>Git stores only the pointer; dvc push and pull move the real data to and from remote storage.</desc>
<defs><marker id="b0306a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0306b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">DVC: pointer in Git, data in remote</text>
<rect class="bx" x="20" y="38" width="200" height="150" rx="8"/>
<text class="s m" x="32" y="58">Git repo</text>
<rect class="bx" x="32" y="68" width="176" height="30" rx="5"/><text class="mono s" x="120" y="87.2" text-anchor="middle">train.py</text>
<rect class="bxa" x="32" y="106" width="176" height="44" rx="5"/><text class="mono s" x="120" y="124.2" text-anchor="middle">training_images.dvc</text><text class="mono s" x="120" y="140.2" text-anchor="middle">hash: 3f9a…</text>
<text class="s ok" x="32" y="174">small text files</text>
<rect class="bx" x="280" y="38" width="180" height="150" rx="8"/>
<text class="s m" x="292" y="58">remote: S3 / GCS</text>
<rect class="bxo" x="292" y="68" width="156" height="44" rx="5"/><text class="s" x="370" y="86.2" text-anchor="middle">images v1</text><text class="s" x="370" y="102.2" text-anchor="middle">40 GB</text>
<rect class="bxo" x="292" y="124" width="156" height="44" rx="5"/><text class="s" x="370" y="142.2" text-anchor="middle">images v2</text><text class="s" x="370" y="158.2" text-anchor="middle">40 GB</text>
<path class="la" d="M208,118 H290" marker-end="url(#b0306a)"/>
<text class="s ac" x="248" y="110" text-anchor="middle">push</text>
<path class="lo" d="M290,140 H210" marker-end="url(#b0306b)"/>
<text class="s ok" x="248" y="158" text-anchor="middle">pull</text>
<text class="mono s ac" x="20" y="218">git checkout v2 &amp;&amp; dvc pull</text>
<text class="s m" x="20" y="238">→ the exact data model v2 trained on</text>
</svg>
<figcaption>Git stores only the pointer; dvc push and pull move the real data to and from remote storage.</figcaption>
</figure>

Most teams skip DVC until question hits: "which data did model v2.3 train on?" Nobody answers with confidence. Then DVC gets adopted. Nearby tool worth knowing: **MLflow**'s data tracking, which logs dataset references with experiment runs. Less rigorous than DVC for real version control, but smooth if you already track experiments with MLflow.

### Feature Stores — Solving Train/Serve Skew

Here is problem that hides until it costs weeks of debugging. During training, features come from batch job — maybe Spark pipeline computing rolling averages, user activity counts, time-since-last-event. During inference, same features get recomputed in real time, in different codebase. Then implementations slowly diverge. Windowing logic differs here. Null handling differs there. Production performance drops, and nobody knows why.

**Feature store** (Feast, Tecton, Hopsworks) solves this by serving precomputed features consistently to training and inference. Compute once. Serve everywhere. Same feature vector used in training row is same one model sees at prediction time.

<figure class="dg">
<svg viewBox="0 0 480 314" role="img" aria-label="Without a feature store, a batch job feeds training and separate real-time code feeds serving, and the two drift apart. With a feature store, features are computed once and the same values go to training and serving."><title>Without a feature store, a batch job feeds training and separate real-time code feeds serving, and the two drift apart. With a feature store, features are computed once and the same values go to training and serving.</title><desc>Two codebases drift into train/serve skew; a feature store computes once and serves both.</desc>
<defs><marker id="b0306c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0306d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0306e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Without a feature store</text>
<rect class="bx" x="20" y="36" width="130" height="34" rx="5"/><text class="s" x="85" y="57.2" text-anchor="middle">raw events</text>
<rect class="bxw" x="190" y="36" width="130" height="34" rx="5"/><text class="s" x="255" y="57.2" text-anchor="middle">batch job (Spark)</text>
<rect class="bxw" x="190" y="82" width="130" height="34" rx="5"/><text class="s" x="255" y="103.2" text-anchor="middle">real-time code</text>
<path class="ln" d="M150,53 H188" marker-end="url(#b0306c)"/>
<path class="ln" d="M170,53 V99 H188" marker-end="url(#b0306c)"/>
<rect class="bx" x="350" y="36" width="110" height="34" rx="5"/><text class="s" x="405" y="57.2" text-anchor="middle">training</text>
<rect class="bx" x="350" y="82" width="110" height="34" rx="5"/><text class="s" x="405" y="103.2" text-anchor="middle">serving</text>
<line class="lw" x1="320" y1="53" x2="348" y2="53" marker-end="url(#b0306d)"/>
<line class="lw" x1="320" y1="99" x2="348" y2="99" marker-end="url(#b0306d)"/>
<text class="s wa" x="20" y="140">two codebases drift: windows, nulls → skew</text>
<line class="gr" x1="20" y1="156" x2="460" y2="156"/>
<text class="h" x="20" y="182">With a feature store (Feast, Tecton)</text>
<rect class="bx" x="20" y="198" width="130" height="34" rx="5"/><text class="s" x="85" y="219.2" text-anchor="middle">raw events</text>
<rect class="bxo" x="190" y="198" width="130" height="80" rx="5"/><text class="s" x="255" y="234.2" text-anchor="middle">compute once</text><text class="s" x="255" y="250.2" text-anchor="middle">feature store</text>
<line class="ln" x1="150" y1="215" x2="188" y2="215" marker-end="url(#b0306c)"/>
<rect class="bx" x="350" y="198" width="110" height="34" rx="5"/><text class="s" x="405" y="219.2" text-anchor="middle">training</text>
<rect class="bx" x="350" y="244" width="110" height="34" rx="5"/><text class="s" x="405" y="265.2" text-anchor="middle">serving</text>
<line class="lo" x1="320" y1="215" x2="348" y2="215" marker-end="url(#b0306e)"/>
<line class="lo" x1="320" y1="261" x2="348" y2="261" marker-end="url(#b0306e)"/>
<text class="s ok" x="20" y="302">same feature vector in both places</text>
</svg>
<figcaption>Two codebases drift into train/serve skew; a feature store computes once and serves both.</figcaption>
</figure>

When do you need one? Most teams do not — not until five or more production models share overlapping features, or train/serve parity becomes real pain. Small team with one or two models often does fine with well-tested Python module imported by training pipeline and serving endpoint. Feature stores solve scaling problems, not starting problems.

### Synthetic Data — Manufacturing What You Can't Collect

Sometimes real data is scarce, expensive to label, or legally untouchable. Medical records you cannot share. Financial transactions too sensitive to export. New product category with no historical data. Synthetic data generation tries to solve this by creating fake-but-statistically-plausible data.

Tooling is useful now. **Faker** generates realistic names, addresses, phone numbers — good for populating test databases. For statistically faithful tabular data, **SDV** (Synthetic Data Vault) offers models like **CTGAN** and **GaussianCopula** that learn joint distributions and correlations in real data, then sample new rows that preserve those patterns. For images, GANs and diffusion models have done this for years.

But here is fundamental limitation: synthetic data only captures patterns already present in real data. It cannot invent unseen edge cases. It cannot generate weird outlier that crashes pipeline on Tuesday morning. Synthetic data is mirror, not crystal ball. Teams that rely on it too much get blindsided when production data looks nothing like generator output.

### Tabular Data Augmentation — Why It's Harder Than Images

With images, augmentation is intuitive. Flip horizontally, rotate 15 degrees, adjust brightness — augmented image stays valid. With tabular data, no free lunch. You cannot "rotate" row of features. Each column has its own semantics, scale, and relationship to every other column.

Still, few techniques help. **Mixup** takes two training samples and creates new one by interpolating features and label — if sample A has label 0.0 and sample B has label 1.0, mixed sample might have label 0.3 with features that are 70% A and 30% B. This promotes smoother decision boundaries and helps generalization. Catch: you cannot mix categorical features arithmetically. What is 70% "red" and 30% "blue"? Exactly. For categoricals, pick one or encode them first.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Row A with label 0.0 and row B with label 1.0 are mixed 70 to 30. Each numeric feature and the label become 0.7 of A plus 0.3 of B, so the label is 0.3. A category like red or blue cannot be mixed this way."><title>Row A with label 0.0 and row B with label 1.0 are mixed 70 to 30. Each numeric feature and the label become 0.7 of A plus 0.3 of B, so the label is 0.3. A category like red or blue cannot be mixed this way.</title><desc>Mixup blends numbers and labels in one ratio; categories cannot be blended (example feature values).</desc>
<text class="h" x="20" y="22">Mixup on two rows, λ = 0.7</text>
<text class="s m" x="190" y="50" text-anchor="middle">income</text>
<text class="s m" x="280" y="50" text-anchor="middle">age</text>
<text class="s m" x="370" y="50" text-anchor="middle">label</text>
<text class="s" x="20" y="81">A</text>
<rect class="bx" x="150" y="60" width="80" height="30" rx="3"/>
<text class="mono s" x="190" y="80" text-anchor="middle">2.0</text>
<rect class="bx" x="240" y="60" width="80" height="30" rx="3"/>
<text class="mono s" x="280" y="80" text-anchor="middle">10</text>
<rect class="bx" x="330" y="60" width="80" height="30" rx="3"/>
<text class="mono s" x="370" y="80" text-anchor="middle">0.0</text>
<text class="s" x="20" y="121">B</text>
<rect class="bx" x="150" y="100" width="80" height="30" rx="3"/>
<text class="mono s" x="190" y="120" text-anchor="middle">4.0</text>
<rect class="bx" x="240" y="100" width="80" height="30" rx="3"/>
<text class="mono s" x="280" y="120" text-anchor="middle">20</text>
<rect class="bx" x="330" y="100" width="80" height="30" rx="3"/>
<text class="mono s" x="370" y="120" text-anchor="middle">1.0</text>
<text class="s ok" x="20" y="161">0.7A + 0.3B</text>
<rect class="bxo" x="150" y="140" width="80" height="30" rx="3"/>
<text class="mono s" x="190" y="160" text-anchor="middle">2.6</text>
<rect class="bxo" x="240" y="140" width="80" height="30" rx="3"/>
<text class="mono s" x="280" y="160" text-anchor="middle">13</text>
<rect class="bxo" x="330" y="140" width="80" height="30" rx="3"/>
<text class="mono s" x="370" y="160" text-anchor="middle">0.3</text>
<text class="mono s m" x="20" y="204">2.6 = 0.7·2.0 + 0.3·4.0</text>
<text class="mono s wa" x="20" y="228">categorical: 0.7·"red" + 0.3·"blue" = ?</text>
<text class="s wa" x="20" y="248">pick one, or encode first</text>
</svg>
<figcaption>Mixup blends numbers and labels in one ratio; categories cannot be blended (example feature values).</figcaption>
</figure>

**Feature noise** (also called jittering) adds small Gaussian noise to continuous features — perturbing each value slightly to create "nearby" sample. Keep noise proportional to each feature's natural variance, or you generate physically impossible data points. **Row dropout** randomly masks some features to zero, simulating missing data and forcing model to handle incomplete inputs.

None of these match image augmentation power. But when data is scarce and everything else failed, they can squeeze out few more performance points. Always validate on untouched real data to make sure augmentation helps.

### Delta Lake and the Lakehouse Pattern

**Delta Lake** adds ACID transactions and time travel to data lakes — usually Parquet files on S3 with no guarantees on consistency or versioning. With Delta Lake, you can query data as it existed at any point in time: `df = spark.read.format("delta").option("timestampAsOf", "2024-01-15").load(path)`. Failed writes do not corrupt data. Concurrent reads and writes do not step on each other.

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="A time line of table versions v0 to v3. A read with timestampAsOf 2024-01-15 returns version v1 exactly. A failed write creates no version, so readers keep seeing v3."><title>A time line of table versions v0 to v3. A read with timestampAsOf 2024-01-15 returns version v1 exactly. A failed write creates no version, so readers keep seeing v3.</title><desc>Time travel reads any past version; a failed write never becomes a version.</desc>
<defs><marker id="b0306f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0306g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Delta Lake: each commit is a version</text>
<line class="ln" x1="30" y1="90" x2="450" y2="90" marker-end="url(#b0306f)"/>
<text class="s m" x="450" y="110" text-anchor="end">time</text>
<rect class="bxa" x="44" y="62" width="52" height="28" rx="5"/><text class="mono s" x="70" y="80.2" text-anchor="middle">v0</text>
<rect class="bxo" x="144" y="62" width="52" height="28" rx="5"/><text class="mono s" x="170" y="80.2" text-anchor="middle">v1</text>
<rect class="bxa" x="244" y="62" width="52" height="28" rx="5"/><text class="mono s" x="270" y="80.2" text-anchor="middle">v2</text>
<rect class="bxa" x="344" y="62" width="52" height="28" rx="5"/><text class="mono s" x="370" y="80.2" text-anchor="middle">v3</text>
<text class="s ok" x="170" y="48" text-anchor="middle">2024-01-15</text>
<rect class="bxw" x="404" y="62" width="40" height="28" rx="4"/>
<text class="s wa" x="424" y="81" text-anchor="middle">✗</text>
<text class="s wa" x="424" y="48" text-anchor="middle">failed</text>
<path class="la" d="M170,150 V94" marker-end="url(#b0306g)"/>
<rect class="bx" x="40" y="152" width="260" height="32" rx="5"/><text class="mono s" x="170" y="172.2" text-anchor="middle">timestampAsOf "2024-01-15"</text>
<text class="s ac" x="40" y="208">reads the table exactly as it was</text>
<text class="s wa" x="40" y="228">a failed write adds no version:</text>
<text class="s wa" x="40" y="246">readers still see v3</text>
</svg>
<figcaption>Time travel reads any past version; a failed write never becomes a version.</figcaption>
</figure>

**Lakehouse** pattern combines flexibility of data lake (store anything, any format, cheaply) with reliability of data warehouse (transactions, schema enforcement, query optimization). It has become default architecture for organizations that outgrow simple Parquet-on-S3 but do not want warehouse prices for everything. If someone mentions "medallion architecture" — bronze, silver, gold layers — that is lakehouse vocabulary.

### Privacy Regulations — GDPR, CCPA, HIPAA

As ML engineer, you probably did not enter field to read legal documents. But these three acronyms find you eventually. Better to understand what they mean for pipelines before hard lesson arrives.

**GDPR** (EU) established right to erasure — users can demand data deletion. If that data already trained model, weights might still encode it. This reality created **machine unlearning**: techniques to "remove" one training example's influence from model weights without retraining from scratch. Still active research area. Not solved problem.

**CCPA** (California) grants similar rights with broader definition of "sale" that can include sharing data with model providers. **HIPAA** (US healthcare) requires de-identification by removing 18 specific identifiers under Safe Harbor method, or by getting statistician certification that re-identification risk is sufficiently low.

Practical impact on daily work boils down to three principles: **data minimization** — collect only what model needs, not everything available. **Purpose limitation** — fraud detection training data cannot quietly become marketing data without fresh consent. **data lineage** — track which records went into which training runs, because erasure requests mean you must know which models are affected.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="User 42 asks for erasure. A lineage log shows their record went into training runs A and C, so models A and C are affected; run B and model B are not."><title>User 42 asks for erasure. A lineage log shows their record went into training runs A and C, so models A and C are affected; run B and model B are not.</title><desc>Only a lineage log can tell you which models an erased record went into.</desc>
<defs><marker id="b0306j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0306k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Erasure request needs lineage</text>
<rect class="bxw" x="20" y="90" width="110" height="40" rx="5"/><text class="s" x="75" y="106.2" text-anchor="middle">user 42</text><text class="s" x="75" y="122.2" text-anchor="middle">erase me</text>
<rect class="bxa" x="190" y="50" width="100" height="32" rx="5"/><text class="s" x="240" y="70.2" text-anchor="middle">run A</text>
<rect class="bxw" x="350" y="50" width="110" height="32" rx="5"/><text class="s" x="405" y="70.2" text-anchor="middle">model A</text>
<line class="ln" x1="290" y1="66" x2="348" y2="66" marker-end="url(#b0306j)"/>
<path class="lw" d="M130,110 C160,110 160,66 188,66" marker-end="url(#b0306k)"/>
<rect class="bx" x="190" y="110" width="100" height="32" rx="5"/><text class="s" x="240" y="130.2" text-anchor="middle">run B</text>
<rect class="bx" x="350" y="110" width="110" height="32" rx="5"/><text class="s" x="405" y="130.2" text-anchor="middle">model B</text>
<line class="ln" x1="290" y1="126" x2="348" y2="126" marker-end="url(#b0306j)"/>
<rect class="bxa" x="190" y="170" width="100" height="32" rx="5"/><text class="s" x="240" y="190.2" text-anchor="middle">run C</text>
<rect class="bxw" x="350" y="170" width="110" height="32" rx="5"/><text class="s" x="405" y="190.2" text-anchor="middle">model C</text>
<line class="ln" x1="290" y1="186" x2="348" y2="186" marker-end="url(#b0306j)"/>
<path class="lw" d="M130,110 C160,110 160,186 188,186" marker-end="url(#b0306k)"/>
<text class="s ac" x="20" y="236">lineage log: which records → which runs</text>
<text class="s wa" x="20" y="256">models A and C still hold user 42</text>
<text class="s wa" x="20" y="274">→ retrain or machine unlearning</text>
</svg>
<figcaption>Only a lineage log can tell you which models an erased record went into.</figcaption>
</figure>

### Differential Privacy — The Privacy/Utility Tradeoff

Differential privacy provides mathematical guarantees that no individual record can be extracted from query results or model outputs. Mechanism is simple in principle: add carefully calibrated noise so presence or absence of one record does not meaningfully change output. Apple uses it for keyboard statistics. Google uses it for Chrome browsing data.

For ML training, implementation is **DP-SGD** — differentially private stochastic gradient descent. It clips per-sample gradients (so no single example can dominate update) and adds noise. It works. But it costs accuracy. Typical degradation is 5-15%, which is large when every percentage point matters. Tradeoff is real and unavoidable: more privacy guarantees mean more noise, which means less model accuracy. Active research tries to shrink gap, but this is still frontier territory.

<figure class="dg">
<svg viewBox="0 0 480 298" role="img" aria-label="Per-sample gradients drawn as arrows from one point. One arrow longer than the clip circle of radius C is cut down to length C. Then gradients are averaged and noise is added, costing about 5 to 15 percent accuracy."><title>Per-sample gradients drawn as arrows from one point. One arrow longer than the clip circle of radius C is cut down to length C. Then gradients are averaged and noise is added, costing about 5 to 15 percent accuracy.</title><desc>DP-SGD caps every sample's gradient at length C and adds noise, so no one record dominates.</desc>
<defs><marker id="b0306h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0306i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">DP-SGD on one batch</text>
<circle class="ln dash" cx="110" cy="140" r="50"/>
<text class="s m" x="148" y="206">clip norm C</text>
<path class="la" d="M110,140 l30,-20" marker-end="url(#b0306h)"/>
<path class="la" d="M110,140 l-25,-30" marker-end="url(#b0306h)"/>
<path class="lw dash" d="M110,140 l95,-60"/>
<path class="la" d="M110,140 l40.6,-25.6" marker-end="url(#b0306h)"/>
<path class="la" d="M110,140 l10,35" marker-end="url(#b0306h)"/>
<text class="s wa" x="215" y="84">one huge gradient</text>
<text class="s wa" x="215" y="102">cut to length C</text>
<text class="s" x="270" y="150">1. clip each sample</text>
<text class="s" x="270" y="170">2. average</text>
<text class="s" x="270" y="190">3. add noise</text>
<text class="s ok" x="270" y="220">no single record</text>
<text class="s ok" x="270" y="238">can dominate</text>
<text class="s wa" x="20" y="266">more noise → more privacy → lower accuracy</text>
<text class="s wa" x="20" y="286">typical cost: 5–15% accuracy</text>
</svg>
<figcaption>DP-SGD caps every sample's gradient at length C and adds noise, so no one record dominates.</figcaption>
</figure>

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
