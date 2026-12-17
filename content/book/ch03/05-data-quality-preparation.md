# Data Quality & Preparation

*Labeling · Augmentation · Validation · Drift*

## Idea
Label quality sets a ceiling that no model can pass. Get good labels cheaply, add safe augmentation, and put automatic checks on data before and after deployment.

## Picture
```mermaid
flowchart LR
  A["Unlabeled data"] --> B["Annotation guidelines"]
  B --> C["Labeling<br/>manual, Snorkel, active learning"]
  C --> D["Agreement check<br/>Cohen's Kappa"]
  D --> E["Find bad labels<br/>Cleanlab"]
  E --> F["Augmentation<br/>flips, CutMix, MixUp, text"]
  F --> G["Validation gates<br/>Great Expectations, Pandera"]
  G --> H["Train and deploy"]
  H --> I["Drift detection<br/>KS, PSI, Evidently"]
  J["Data contracts"] -.->|"prevent silent changes"| G
```

Spent embarrassing amount of time tuning hyperparameters on sentiment classifier before finding roughly eight percent of training labels were wrong. Not subtle edge cases — outright flipped labels. Positive reviews marked negative. Sarcastic comments marked positive. I swapped in fancier architecture. Tried curriculum learning. Adjusted class weights. Nothing moved beyond 87% accuracy. Then colleague suggested audit of random label sample. Three days of manual review and re-labeling later, same baseline model hit 94%. That week data quality became my problem. Here dive.

Data quality and preparation = machinery between raw data and trained model. It covers label creation and validation, synthetic expansion of training examples, and catching silent data corruption before it poisons production system. Field matured fast — tools like Snorkel, Cleanlab, Great Expectations, and Evidently AI turned ad-hoc scripts into principled frameworks.

## The Labeling Problem

Imagine building spam classifier for small email startup. You have 50,000 unlabeled emails in database. Model must learn spam vs not-spam, and supervised learning needs labels — human judgments attached to each email saying which category it belongs to. Label is ground truth model tries to approximate. Without it, supervised learning does not start.

Think of labels as kitchen ingredients. Brilliant chef with rotten tomatoes makes terrible sauce. Knife work precision does not matter. Stove calibration does not matter. Ingredient quality sets ceiling technique cannot exceed. Same with models. Architecture, optimizer, learning rate schedule — chef skill. Wrong labels teach model to reproduce mistakes. Analogy felt too simple until I lived it. Now first thing I check.

Core tension: labels cost money. Trained annotator might label 200 emails per hour. At that rate, 50,000 emails take 250 hours of human labor. That is for relatively easy binary task. Medical image annotation, where radiologist examines each scan, is far slower and more expensive. Data preparation keeps asking one question: how get most accurate labels for least cost?

## Writing Annotation Guidelines That Actually Work

Most underrated step in labeling project: write rulebook before labeling starts. These are **annotation guidelines** — document telling annotators exactly how to decide, especially on ambiguous cases.

Back to spam classifier. "Label each email as spam or not-spam" sounds clear. Then annotator sees marketing email from service user signed up for. Spam? What about phishing email that looks like bank notification? What about newsletter user has not opened in six months? Without explicit boundary-case rules, each annotator makes different call. Labels reflect individual judgment, not consistent task definition.

Good guidelines need three things: positive examples for each class ("this IS spam because..."), negative near-misses ("this looks like spam but is not because user opted in"), and escalation path for real ambiguity ("if you cannot decide after 30 seconds, flag it for review"). One day spent writing thorough guidelines saves weeks of re-labeling later. Not exaggeration — I have seen labeling projects restart from scratch because nobody wrote guidelines first.

Tooling side: **Label Studio** is open-source and handles images, text, audio, and video. **Prodigy**, built by spaCy team, is NLP-optimized with built-in active learning. **CVAT** is best for bounding boxes and video tracking. Choice depends on data modality and whether you need managed workforce.

## Measuring Annotator Agreement

If one person labels whole dataset, you have invisible problem. Maybe that person labels conservatively and misses real spam. Maybe they label aggressively and flag legitimate emails. You would not know. Fix: have at least two annotators label same subset, then measure agreement.

Raw agreement percentage tempts, but misleads. If 95% of emails are not-spam, two annotators who always guess "not-spam" agree 95% of time and do nothing useful. Need metric that corrects for chance agreement. That metric is **Cohen's Kappa**.

Formula: κ = (p\_observed − p\_expected) / (1 − p\_expected). Numerator measures agreement above pure chance. Denominator normalizes so perfect agreement gives κ = 1. κ below 0.60 means task definition or guidelines need work — annotators make different judgment calls too often. Above 0.80 means strong agreement. Middle range means gray zone; better guidelines may still help.

```python
from sklearn.metrics import cohen_kappa_score

annotator_1 = ['spam','spam','ham','spam','ham','ham','spam','spam','ham','spam']
annotator_2 = ['spam','spam','ham','ham','ham','ham','spam','spam','ham','spam']

kappa = cohen_kappa_score(annotator_1, annotator_2)
print(f"Cohen's Kappa: {kappa:.3f}")  # 0.800
```

Code compares two label lists element by element. Score of 0.80 means annotators agree substantially beyond chance. When you have three or more annotators, **Fleiss' Kappa** generalizes same idea — chance-corrected agreement across N raters, not two.

Quality-control trick: **honeypot examples**. These are items with known correct answers slipped into annotation queue without telling annotators. If someone misses honeypots consistently, whole batch needs review. Pair this with adjudication process — two annotators label everything, auto-accept agreements, send disagreements to senior reviewer. Combo catches errors without doubling cost.

## Weak Supervision — When You Can't Afford to Label Everything

Back to 50,000 emails. Even with good guidelines, manual labeling is slow. Alternative: write small programs that guess labels with heuristics. Each program is noisy and incomplete — maybe it handles only narrow slice of cases — but dozens of noisy guesses combined can still become useful.

That is core idea behind **weak supervision**, and **Snorkel** made it practical. You write **labeling functions** — small Python functions encoding rules, keyword matches, pattern heuristics, or output from cheap external model. Each function can vote spam, vote ham, or abstain for any email.

```python
from snorkel.labeling import labeling_function

SPAM, HAM, ABSTAIN = 1, 0, -1

@labeling_function()
def lf_contains_free_money(x):
    # Emails mentioning "free money" are almost certainly spam
    return SPAM if "free money" in x.text.lower() else ABSTAIN

@labeling_function()
def lf_short_email(x):
    # Very short emails from contacts tend to be legitimate
    return HAM if len(x.text.split()) < 5 else ABSTAIN

@labeling_function()
def lf_known_sender(x):
    # Emails from the user's contact list are ham
    return HAM if x.sender in known_contacts else ABSTAIN

@labeling_function()
def lf_suspicious_url(x):
    # Emails with shortened URLs are likely spam
    return SPAM if "bit.ly" in x.text or "tinyurl" in x.text else ABSTAIN
```

Each labeling function stays intentionally narrow. `lf_contains_free_money` fires only on emails containing that exact phrase — it abstains on everything else. `lf_known_sender` knows only contact list — it says nothing about stranger emails. Individually, each function is incomplete and noisy. Power comes from combining them.

Snorkel's **LabelModel** takes all votes from all labeling functions and learns which ones to trust. Functions that agree with each other and with high-confidence examples get more weight. Functions that contradict reliable ones get discounted. Output is **probabilistic labels** — not hard spam/ham decisions, but confidence scores like "82% likely spam." You can use them directly as soft labels or threshold them into hard labels for training.

First time I saw Snorkel's noisy heuristic labels beat labels I curated by hand, I did not believe result. I re-ran experiment twice. Reason: statistics. Twenty imperfect signals, weighted properly, can beat small set of perfect signals when imperfect signals cover much more data. Production teams have reported 70% reductions in manual labeling effort with this approach.

Tradeoff is real. Weak supervision works beautifully for tasks with clear heuristic signals — spam detection, information extraction, medical coding. For highly subjective tasks like sarcasm detection or aesthetic judgment, where "rules" are too subtle to encode in functions, it produces unreliable labels. Use it when heuristics exist. Invest in manual annotation when they do not.

## Active Learning — Labeling the Examples That Matter Most

Different angle on label cost problem. You have million unlabeled emails and budget for 10,000 labels. Which 10,000 do you label? Random sampling is naive. It wastes budget on easy examples — emails obviously spam or obviously legitimate. Model learns little from those.

**Active learning** flips selection process. Instead of picking random emails to label, ask model which examples confuse it most, then label those first. If model is already 99% sure email is spam, labeling teaches almost nothing. If model is stuck at 52% confidence — basically coin flip — that email sits on decision boundary, and labeling gives maximum information.

Simplest version is **uncertainty sampling**. Train initial model on whatever labels you have, run it on unlabeled pool, and pick examples where model confidence is lowest.

```python
import numpy as np

def uncertainty_sample(model, X_unlabeled, n=100):
    probs = model.predict_proba(X_unlabeled)
    # For each example, how uncertain is the model?
    # If max probability is 0.51, the model is nearly guessing
    uncertainty = 1 - np.max(probs, axis=1)
    # Return indices of the n most uncertain examples
    return np.argsort(uncertainty)[-n:]
```

`predict_proba` gives model confidence for each class. Subtracting maximum from 1 gives confusion measure — high values mean model is torn between classes. Sort by confusion. Take top n.

Full loop: train model on initial labeled set, score unlabeled pool, select most uncertain examples, send them to annotators, add new labels to training set, retrain, repeat. Each cycle makes model smarter on examples it struggled with.

More sophisticated variant: **query by committee**. Train multiple models — ensemble or committee — and pick examples where members disagree most. If three random forests and two neural networks disagree on whether email is spam, that email is genuinely ambiguous and worth labeling.

Real-world results are strong. Teams using active learning often reach same accuracy with 50–80% fewer labels than random sampling. In one medical imaging study, uncertainty sampling matched 450 random labels using only 200 targeted ones — 55% less annotation effort. Catch: infrastructure. You need pipeline that retrains models, scores unlabeled pools, and routes selected examples to annotators in tight loop. Engineering work. Usually worth label savings.

## Finding Bad Labels After the Fact

Sometimes damage is already done. You collected labels — maybe through crowdsourcing, maybe through legacy process — and you suspect some are wrong. Auditing all labels manually costs too much. Question: can you find bad ones automatically?

This is exactly what **Cleanlab** does, built on method called **Confident Learning**. Core idea: if you train model and it repeatedly predicts different class than given label with high confidence, label is probably wrong. Model is not confused. Label is.

Workflow is straightforward. Train classifier on noisy labeled dataset. Use cross-validation to get out-of-sample predicted probabilities for every example — this prevents model from memorizing its own training labels. Then pass probabilities and given labels to Cleanlab, which estimates joint distribution of "true label" vs. "given label" and flags likely errors.

```python
from cleanlab import Datalab

# predicted_probs: shape (n_samples, n_classes) from cross-validated model
# labels: the given (possibly noisy) labels

lab = Datalab(data={"labels": labels}, label_name="labels")
lab.find_issues(pred_probs=predicted_probs)

# Get indices of likely label errors, ranked by severity
issue_df = lab.get_issues()
errors = issue_df[issue_df["is_label_issue"]].sort_values("label_quality", ascending=True)
print(f"Found {len(errors)} likely label errors out of {len(labels)} examples")
```

`find_issues` compares model's predicted probability distribution against given label for each example. If model assigns 95% probability to "ham" but label says "spam," that is strong signal label is wrong. Cleanlab ranks issues by severity so you can review worst offenders first.

In practice, real-world datasets often contain 5–10% label errors. Fixing even worst 2–3% usually gives noticeable accuracy boost — sometimes more than architecture change would. I still get knot in stomach thinking about months spent debugging model when problem sat in labels.

## Data Augmentation — Manufacturing Training Signal

Shift from label quality to data quantity. Even with perfect labels, more training data usually helps. But collecting and labeling new data is expensive. **Data augmentation** offers shortcut: create new training examples by applying transformations to existing ones.

Back to kitchen analogy — augmentation is like chef who cannot get more tomatoes but learns ten different cuts. Each slice shows same tomato from different angle, and model trained on all angles learns "tomato" regardless of cut. Technically, augmentation acts as regularizer. It smooths loss landscape like dropout or weight decay, but from data side instead of model side.

Consider model trained on 1,000 cat photos. Without augmentation, it memorizes "tabby on blue couch" — specific pixels, specific background. Flip image horizontally and model hesitates. It learned couch, not cat. Augmentation forces model to find features that survive transformations: ear shape, whisker pattern, spine curve. Those features generalize.

```python
import torchvision.transforms as T

train_transform = T.Compose([
    T.RandomResizedCrop(224, scale=(0.08, 1.0)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=15),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

`RandomResizedCrop` crops random region and resizes it — forcing model to recognize objects at different scales and positions. `RandomHorizontalFlip` mirrors image with 50% probability. `RandomRotation` tilts it slightly. `ColorJitter` randomly shifts brightness, contrast, saturation, and hue — same cat under fluorescent light looks different than under sunlight, but still cat. `Normalize` standardizes pixel values to what pretrained models expect.

Critical rule: never augment validation or test set. Those must reflect real data distribution. If you augment them, evaluation metrics become meaningless — you measure model performance on synthetic transformations, not real-world inputs.

## Mixing Strategies and Text Augmentation

Standard transforms modify one image. Mixing strategies go further — they combine two images into one and mix labels proportionally.

**CutMix** takes rectangular patch from one image and pastes it onto another. If patch covers 30% of image area, label becomes 70% "original class" + 30% "patch class." This forces network to attend to all image regions, not fixate on one discriminative area. It is especially effective when occlusion matters — object detection, segmentation — because model learns to predict even when part of object is hidden.

**MixUp** uses different approach: linearly blend two whole images together, and blend labels by same ratio. Result is ghostly superimposition. This creates smoother decision boundaries and strongly regularizes against overconfidence. In practice, MixUp is better for classification with noisy labels, while CutMix is better when you need localization. Both can be combined, and modern Vision Transformer recipes often stack both.

For text, augmentation is trickier because language has structure and random perturbation can destroy it. **Back-translation** — translating to another language and back — gives highest-quality paraphrases but is slow. **Synonym replacement** via WordNet is fast but shallow. **LLM paraphrasing** gives best quality-to-effort ratio in 2024, though per-example cost adds up.

For tabular data, augmentation is less mature. **SMOTE** synthesizes minority-class examples by interpolating between neighbors — useful for class imbalance. **Gaussian noise injection** adds small random perturbations to numeric features. Both act as regularizers, though neither is as transformative as image augmentation.

#### The One Rule of Augmentation

Rule: every transformation must preserve label. Flipping car horizontally? Fine — car stays car. Rotating handwritten "6" by 180°? Now "9." Transformation broke label. If you are unsure whether transform preserves label, do not apply it. Domain knowledge required. No shortcut.

## Test-Time Augmentation

Augmentation is not only for training. At inference time, you can run same input through several augmented versions — different crops, horizontal flip, slight rotation — and average model predictions. This is **test-time augmentation (TTA)**, and it typically gives 1–2% accuracy boost with no retraining.

```python
import torch

model.eval()
with torch.no_grad():
    predictions = []
    for _ in range(5):
        augmented = train_transform(image)
        pred = model(augmented.unsqueeze(0))
        predictions.append(pred)
    final_pred = torch.stack(predictions).mean(dim=0)
```

Each loop pass applies different random augmentation. Five predictions represent model judgment from five slightly different views, and averaging cancels noise. Tradeoff: inference latency — five forward passes take five times as long. Use TTA when accuracy matters more than speed, like medical diagnosis or competition submissions.

## Data Validation — Unit Tests for DataFrames

Scenario still haunts me. Team spends three months building elaborate recommendation model. They deploy it. Accuracy craters within two weeks. Root cause? Upstream service changed date column from `YYYY-MM-DD` to `DD/MM/YYYY`. Model was fine. Data was not. Nobody had single check to catch it.

Fixing data issue at ingestion costs almost nothing — schema check, range assertion, null count. Fixing it after model retrains on corrupted data and ships to production costs incident response, rollbacks, and lost trust. Data validation exists to catch problems early, before they compound. Think building inspection for kitchen — check ingredients before chef starts cooking, not after dish is served.

**Great Expectations** is most established framework here. You write declarative "expectations" about what data should look like — data equivalent of unit tests.

```python
import great_expectations as gx

context = gx.get_context()
validator = context.sources.pandas_default.read_dataframe(df)

# Each expectation is a single assertion about your data
validator.expect_column_values_to_not_be_null("user_id")
validator.expect_column_values_to_be_between("age", min_value=0, max_value=150)
validator.expect_column_values_to_be_in_set(
    "status", ["active", "inactive", "pending"]
)
validator.expect_table_row_count_to_be_between(min_value=1000, max_value=500000)

results = validator.validate()
```

Each expectation reads like sentence: "expect column values to not be null," "expect column values to be between 0 and 150." When `validate()` runs, it checks every expectation and returns pass/fail report with diagnostics for each failure. Expectations are stored as JSON — version-controllable, shareable across teams, and executable in CI/CD pipelines. Great Expectations checkpoints let you wire checks into Airflow, Prefect, or any orchestrator so pipeline step fails loudly if data misses expectations.

**Pandera** is lighter alternative when you do not need full Great Expectations infrastructure — no HTML reports, no checkpoints, no data docs. Instead, you get Python-native schema that validates DataFrame in one line.

```python
import pandera as pa

schema = pa.DataFrameSchema({
    "age": pa.Column(int, pa.Check.in_range(0, 150)),
    "income": pa.Column(float, pa.Check.greater_than(0)),
    "status": pa.Column(str, pa.Check.isin(["active", "inactive"])),
})

validated_df = schema.validate(df)  # raises SchemaError on failure
```

Use Great Expectations when you need team-wide data quality platform with documentation and monitoring. Use Pandera when you need quick schema guard inside training script. Both beat no validation, which is still where surprising number of production ML systems sit.

## Drift Detection — When Production Stops Looking Like Training

**Data drift** means statistical properties of input data change over time. Customer behavior shifts with seasons. Sensor degrades gradually. Data provider quietly changes schema. Model trained on one distribution, while production serves another. Model does not crash — it quietly makes worse and worse predictions until business metric drops.

Three standard ways detect drift in numeric features. **Kolmogorov-Smirnov (KS) test** measures maximum difference between two cumulative distribution functions — training distribution and production distribution. Large KS statistic with small p-value means distributions look different. **Population Stability Index (PSI)** bins both distributions and computes divergence score: PSI below 0.1 means no meaningful drift, 0.1 to 0.2 means moderate drift, above 0.2 means significant drift worth investigation. PSI is common in financial services and credit scoring. For categorical features, **Chi-square test** compares observed category frequencies against expected ones.

```python
from scipy.stats import ks_2samp

stat, p_value = ks_2samp(train_df["age"], prod_df["age"])
if p_value < 0.05:
    print(f"Drift detected in 'age' (KS stat={stat:.3f}, p={p_value:.4f})")
```

`ks_2samp` takes two value arrays — feature distribution in training and production — and returns test statistic and p-value. P-value below 0.05 means distributions are statistically different at 95% confidence level. In practice, you run this for every feature and flag ones that drift.

**Evidently AI** wraps these statistical tests, and more, into monitoring framework built for ML. You pass reference dataset and current dataset, and it generates reports showing which features drifted, by how much, and whether target distribution shifted too.

```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=train_df, current_data=prod_df)
report.save_html("drift_report.html")
```

Drift threshold setting in production is still hard. Too sensitive and you drown in false alarms every time normal seasonal variation hits. Too lenient and you miss real distribution shifts until damage lands. Teams that do this well run drift checks daily, alert on sustained drift — multiple days, not single spike — and pair statistical detection with business metric monitoring. If KS test and conversion rate move together, something real is happening.

## Data Contracts

Drift detection catches problems after they happen. **Data contracts** try to prevent them. Data contract is formal agreement between data producer — team generating table, API, or event stream — and data consumer — team using it for training or inference. It specifies columns, types, valid ranges, and update cadence — basically schema plus SLA.

This is newer concept, growing out of **data mesh** movement that treats data as product owned by domain teams. Idea: if upstream team wants to change column format, contract forces notification and negotiation with consumers instead of silent downstream ML breakage.

In practice, data contracts are still maturing. Some teams implement them as Protobuf or Avro schemas in central registry. Others use Great Expectations suites as executable contracts. Tooling is fragmented, but principle is sound: make data expectations explicit, shared, and enforced at team boundaries. Data equivalent of API versioning. After silent schema change burns you at 2am, belief comes fast.

## Data Quality in Practice

These tools work best when you treat data tests as first-class pipeline citizens — not afterthoughts, but hard gates that block training when data is broken.

```python
def train_pipeline():
    df = load_data()

    # Gate 1: Schema validation — reject if structure is wrong
    schema.validate(df)

    # Gate 2: Drift check — warn or block if distribution shifted
    check_drift(reference_df, df, threshold=0.2)

    # Gate 3: Label audit — flag suspicious labels for review
    audit_labels(df, model_probs)

    # Only after all gates pass: preprocess and train
    model = train(preprocess(df))
```

Each gate catches different problem class. Schema validation catches structural issues — missing columns, wrong types, unexpected nulls. Drift detection catches distributional issues — data is structurally correct but statistically different from what model expects. Label auditing catches annotation issues — data looks normal but some labels are wrong. Together they form layered defense that catches problems at earliest, cheapest intervention point.

## Recall
1. Why is raw annotator agreement misleading, and what metric fixes it?
2. How does weak supervision with Snorkel produce labels?
3. What is uncertainty sampling in active learning?
4. How does Cleanlab find likely label errors?
5. What is the one rule of augmentation, and which data must never be augmented?
6. How do you read PSI values for drift?

<details><summary>Answers</summary>

1. If 95% of emails are not-spam, two annotators who always guess not-spam agree 95% of the time. Cohen's Kappa corrects for chance; below 0.60 means guidelines need work, above 0.80 means strong agreement.
2. You write narrow labeling functions that vote spam, ham or abstain. The LabelModel learns which functions to trust and outputs probabilistic labels.
3. Train on current labels, score the unlabeled pool, and send the examples where model confidence is lowest to annotators first.
4. It uses cross-validated predicted probabilities; when the model confidently predicts a different class than the given label, the label is probably wrong.
5. Every transformation must preserve the label (a rotated 6 becomes a 9). Never augment validation or test sets.
6. Below 0.1: no meaningful drift. 0.1 to 0.2: moderate drift. Above 0.2: significant drift worth investigation.

</details>

## Related on BackpropBytes
- [087 — PyTorch DataLoader — How Your Training Loop Actually Loads Data](../topics/087-pytorch-dataloader-how-your-training-loop-actually-loads-data.html)
- [038 — Loss functions, callbacks, transforms, data pipelines](../topics/038-loss-functions-callbacks-transforms-data-pipelines.html)
- [045 — Context Managers — PyTorch's Train, Eval, and No-Grad](../topics/045-context-managers-pytorchs-train-eval-and-no-grad.html)
- [12 MLOps](../parts/12-mlops.html)
