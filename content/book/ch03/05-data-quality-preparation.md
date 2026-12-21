# Data Quality & Preparation

*Labeling · Augmentation · Validation · Drift*

## Idea
Label quality sets a ceiling that no model can pass. Get good labels cheaply, add safe augmentation, and put automatic checks on data before and after deployment.

## Picture
```mermaid
flowchart LR
    accTitle: Data Quality & Preparation
    accDescr: Flowchart: Unlabeled data; Annotation guidelines; Labeling manual, Snorkel, active learning; Agreement check Cohen's Kappa; Find bad labels Cleanlab; Augmentation flips, CutMix, ...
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

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="Two rows of ten labels differ at one email. Observed agreement 0.9, chance agreement 0.5, so kappa is 0.80, at the start of the strong band on a scale where below 0.60 means fix the guidelines."><title>Two rows of ten labels differ at one email. Observed agreement 0.9, chance agreement 0.5, so kappa is 0.80, at the start of the strong band on a scale where below 0.60 means fix the guidelines.</title><desc>Kappa takes away the agreement you would get by chance: 0.9 raw becomes 0.80.</desc>
<text class="h" x="20" y="22">Cohen's Kappa on 10 emails</text>
<text class="s m" x="20" y="56">ann 1</text>
<rect class="bxa" x="80" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="97" y="55" text-anchor="middle">S</text>
<rect class="bxa" x="118" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="135" y="55" text-anchor="middle">S</text>
<rect class="bx" x="156" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="173" y="55" text-anchor="middle">H</text>
<rect class="bxw" x="194" y="36" width="34" height="28" rx="3"/>
<text class="mono s wa" x="211" y="55" text-anchor="middle">S</text>
<rect class="bx" x="232" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="249" y="55" text-anchor="middle">H</text>
<rect class="bx" x="270" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="287" y="55" text-anchor="middle">H</text>
<rect class="bxa" x="308" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="325" y="55" text-anchor="middle">S</text>
<rect class="bxa" x="346" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="363" y="55" text-anchor="middle">S</text>
<rect class="bx" x="384" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="401" y="55" text-anchor="middle">H</text>
<rect class="bxa" x="422" y="36" width="34" height="28" rx="3"/>
<text class="mono s" x="439" y="55" text-anchor="middle">S</text>
<text class="s m" x="20" y="90">ann 2</text>
<rect class="bxa" x="80" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="97" y="89" text-anchor="middle">S</text>
<rect class="bxa" x="118" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="135" y="89" text-anchor="middle">S</text>
<rect class="bx" x="156" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="173" y="89" text-anchor="middle">H</text>
<rect class="bxw" x="194" y="70" width="34" height="28" rx="3"/>
<text class="mono s wa" x="211" y="89" text-anchor="middle">H</text>
<rect class="bx" x="232" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="249" y="89" text-anchor="middle">H</text>
<rect class="bx" x="270" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="287" y="89" text-anchor="middle">H</text>
<rect class="bxa" x="308" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="325" y="89" text-anchor="middle">S</text>
<rect class="bxa" x="346" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="363" y="89" text-anchor="middle">S</text>
<rect class="bx" x="384" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="401" y="89" text-anchor="middle">H</text>
<rect class="bxa" x="422" y="70" width="34" height="28" rx="3"/>
<text class="mono s" x="439" y="89" text-anchor="middle">S</text>
<text class="s m" x="80" y="124">S = spam, H = ham; 1 of 10 differ</text>
<text class="mono s" x="20" y="154">p_obs = 9/10 = 0.9</text>
<text class="mono s" x="20" y="174">p_exp = 0.6·0.5 + 0.4·0.5 = 0.5</text>
<text class="mono s ac" x="20" y="194">κ = (0.9 − 0.5) / (1 − 0.5) = 0.80</text>
<rect class="bxw" x="20" y="214" width="264" height="22" rx="0"/>
<rect class="bx" x="284" y="214" width="88" height="22" rx="0"/>
<rect class="bxo" x="372" y="214" width="88" height="22" rx="0"/>
<text class="s wa" x="152" y="229" text-anchor="middle">fix guidelines</text>
<text class="s m" x="328" y="229" text-anchor="middle">gray</text>
<text class="s ok" x="416" y="229" text-anchor="middle">strong</text>
<text class="s m" x="28" y="254" text-anchor="middle">0</text>
<text class="s m" x="284" y="254" text-anchor="middle">0.6</text>
<text class="s m" x="372" y="254" text-anchor="middle">0.8</text>
<text class="s m" x="452" y="254" text-anchor="middle">1</text>
<path class="la" d="M372.0,208 l-5,-8 h10 z"/>
</svg>
<figcaption>Kappa takes away the agreement you would get by chance: 0.9 raw becomes 0.80.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 254" role="img" aria-label="A grid of four emails by four labeling functions. Each cell is a spam vote, a ham vote or an abstain. The LabelModel weighs the functions and outputs soft labels such as 82 percent spam."><title>A grid of four emails by four labeling functions. Each cell is a spam vote, a ham vote or an abstain. The LabelModel weighs the functions and outputs soft labels such as 82 percent spam.</title><desc>Each narrow function votes or abstains; the LabelModel weighs them into probabilistic labels.</desc>
<defs><marker id="b0305a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Labeling functions vote</text>
<text class="s m" x="119" y="48" text-anchor="middle">money</text>
<text class="s m" x="181" y="48" text-anchor="middle">short</text>
<text class="s m" x="243" y="48" text-anchor="middle">known</text>
<text class="s m" x="305" y="48" text-anchor="middle">url</text>
<text class="s m" x="20" y="76">email 1</text>
<rect class="bxa" x="88" y="56" width="58" height="26" rx="3"/>
<text class="mono s" x="117" y="74" text-anchor="middle">S</text>
<rect class="bx" x="150" y="56" width="58" height="26" rx="3"/>
<text class="mono s m" x="179" y="74" text-anchor="middle">–</text>
<rect class="bx" x="212" y="56" width="58" height="26" rx="3"/>
<text class="mono s m" x="241" y="74" text-anchor="middle">–</text>
<rect class="bxa" x="274" y="56" width="58" height="26" rx="3"/>
<text class="mono s" x="303" y="74" text-anchor="middle">S</text>
<text class="s m" x="20" y="108">email 2</text>
<rect class="bx" x="88" y="88" width="58" height="26" rx="3"/>
<text class="mono s m" x="117" y="106" text-anchor="middle">–</text>
<rect class="bxo" x="150" y="88" width="58" height="26" rx="3"/>
<text class="mono s" x="179" y="106" text-anchor="middle">H</text>
<rect class="bxo" x="212" y="88" width="58" height="26" rx="3"/>
<text class="mono s" x="241" y="106" text-anchor="middle">H</text>
<rect class="bx" x="274" y="88" width="58" height="26" rx="3"/>
<text class="mono s m" x="303" y="106" text-anchor="middle">–</text>
<text class="s m" x="20" y="140">email 3</text>
<rect class="bx" x="88" y="120" width="58" height="26" rx="3"/>
<text class="mono s m" x="117" y="138" text-anchor="middle">–</text>
<rect class="bx" x="150" y="120" width="58" height="26" rx="3"/>
<text class="mono s m" x="179" y="138" text-anchor="middle">–</text>
<rect class="bxo" x="212" y="120" width="58" height="26" rx="3"/>
<text class="mono s" x="241" y="138" text-anchor="middle">H</text>
<rect class="bxa" x="274" y="120" width="58" height="26" rx="3"/>
<text class="mono s" x="303" y="138" text-anchor="middle">S</text>
<text class="s m" x="20" y="172">email 4</text>
<rect class="bx" x="88" y="152" width="58" height="26" rx="3"/>
<text class="mono s m" x="117" y="170" text-anchor="middle">–</text>
<rect class="bx" x="150" y="152" width="58" height="26" rx="3"/>
<text class="mono s m" x="179" y="170" text-anchor="middle">–</text>
<rect class="bx" x="212" y="152" width="58" height="26" rx="3"/>
<text class="mono s m" x="241" y="170" text-anchor="middle">–</text>
<rect class="bx" x="274" y="152" width="58" height="26" rx="3"/>
<text class="mono s m" x="303" y="170" text-anchor="middle">–</text>
<text class="s m" x="20" y="202">S spam · H ham · – abstain</text>
<line class="la" x1="338" y1="120" x2="346" y2="120" marker-end="url(#b0305a)"/>
<rect class="bxa" x="348" y="92" width="112" height="56" rx="5"/><text class="s" x="404" y="116.2" text-anchor="middle">LabelModel</text><text class="s" x="404" y="132.2" text-anchor="middle">learns trust</text>
<text class="s ok" x="348" y="174">soft labels:</text>
<text class="s ok" x="348" y="192">e.g. 82% spam</text>
<text class="s ac" x="20" y="224">email 3: votes clash, weights decide</text>
<text class="s wa" x="20" y="242">email 4: no vote, no label</text>
</svg>
<figcaption>Each narrow function votes or abstains; the LabelModel weighs them into probabilistic labels.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="A loop: train model, score the unlabeled pool, pick the most uncertain examples, annotate them, retrain. Uncertainty is one minus the top probability. In one medical study 200 targeted labels matched 450 random ones."><title>A loop: train model, score the unlabeled pool, pick the most uncertain examples, annotate them, retrain. Uncertainty is one minus the top probability. In one medical study 200 targeted labels matched 450 random ones.</title><desc>Label where the model is unsure; in one study 200 chosen labels did the work of 450 random ones.</desc>
<defs><marker id="b0305b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Active learning loop</text>
<rect class="bxa" x="170" y="40" width="140" height="34" rx="5"/><text class="s" x="240" y="61.2" text-anchor="middle">train model</text>
<rect class="bxa" x="320" y="96" width="140" height="34" rx="5"/><text class="s" x="390" y="117.2" text-anchor="middle">score pool</text>
<rect class="bxa" x="170" y="152" width="140" height="34" rx="5"/><text class="s" x="240" y="173.2" text-anchor="middle">pick top-n</text>
<rect class="bx" x="20" y="96" width="140" height="34" rx="5"/><text class="s" x="90" y="117.2" text-anchor="middle">annotate</text>
<path class="la" d="M310,57 H390 V94" marker-end="url(#b0305b)"/>
<path class="la" d="M390,130 V169 H312" marker-end="url(#b0305b)"/>
<path class="la" d="M170,169 H90 V132" marker-end="url(#b0305b)"/>
<path class="la" d="M90,96 V57 H168" marker-end="url(#b0305b)"/>
<text class="mono s" x="212" y="214">uncertainty = 1 − max(prob)</text>
<text class="mono s m" x="212" y="234">p = 0.99 → 0.01  skip</text>
<text class="mono s ok" x="212" y="252">p = 0.52 → 0.48  label</text>
<text class="s m" x="20" y="214">labels to same accuracy</text>
<text class="s" x="20" y="236">random</text>
<rect class="bxw" x="90" y="224" width="110" height="16" rx="2"/>
<text class="s" x="20" y="262">active</text>
<rect class="bxo" x="90" y="250" width="48.8889" height="16" rx="2"/>
<text class="s wa" x="94" y="236">450</text>
<text class="s ok" x="144" y="262">200</text>
</svg>
<figcaption>Label where the model is unsure; in one study 200 chosen labels did the work of 450 random ones.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 274" role="img" aria-label="CutMix pastes a patch of image B covering 30 percent of image A, so the label is 0.7 cat plus 0.3 dog. MixUp blends both whole images by a ratio lambda and blends the labels the same way."><title>CutMix pastes a patch of image B covering 30 percent of image A, so the label is 0.7 cat plus 0.3 dog. MixUp blends both whole images by a ratio lambda and blends the labels the same way.</title><desc>CutMix pastes a patch and MixUp blends whole images; both mix the labels in the same ratio.</desc>
<text class="h" x="20" y="22">Mix two images, mix the labels</text>
<text class="s m" x="20" y="48">A: cat</text>
<rect class="bxa" x="20" y="56" width="80" height="80" rx="2"/>
<text class="s m" x="120" y="48">B: dog</text>
<rect class="bxo" x="120" y="56" width="80" height="80" rx="2"/>
<line class="gr" x1="220" y1="40" x2="220" y2="236"/>
<text class="h" x="240" y="48">CutMix</text>
<rect class="bxa" x="240" y="56" width="80" height="80" rx="2"/>
<rect class="bxo" x="268" y="92" width="48" height="40" rx="0"/>
<text class="s ok" x="336" y="80">patch = 30%</text>
<text class="s ok" x="336" y="100">of the area</text>
<text class="mono s" x="240" y="160">label = 0.7 cat + 0.3 dog</text>
<text class="h" x="240" y="190">MixUp</text>
<rect class="bxa" x="240" y="198" width="80" height="40" rx="2"/>
<rect class="bxo" x="244" y="202" width="80" height="40" rx="2"/>
<text class="s ac" x="336" y="216">blend whole</text>
<text class="s ac" x="336" y="234">images by λ</text>
<text class="mono s" x="240" y="262">label = λ·A + (1−λ)·B</text>
<text class="s m" x="20" y="170">CutMix: helps when</text>
<text class="s m" x="20" y="188">parts are hidden</text>
<text class="s m" x="20" y="218">MixUp: smoother</text>
<text class="s m" x="20" y="236">edges, less overconfident</text>
</svg>
<figcaption>CutMix pastes a patch and MixUp blends whole images; both mix the labels in the same ratio.</figcaption>
</figure>

For text, augmentation is trickier because language has structure and random perturbation can destroy it. **Back-translation** — translating to another language and back — gives highest-quality paraphrases but is slow. **Synonym replacement** via WordNet is fast but shallow. **LLM paraphrasing** gives best quality-to-effort ratio in 2024, though per-example cost adds up.

For tabular data, augmentation is less mature. **SMOTE** synthesizes minority-class examples by interpolating between neighbors — useful for class imbalance. **Gaussian noise injection** adds small random perturbations to numeric features. Both act as regularizers, though neither is as transformative as image augmentation.

#### The One Rule of Augmentation

Rule: every transformation must preserve label. Flipping car horizontally? Fine — car stays car. Rotating handwritten "6" by 180°? Now "9." Transformation broke label. If you are unsure whether transform preserves label, do not apply it. Domain knowledge required. No shortcut.

<figure class="dg">
<svg viewBox="0 0 480 254" role="img" aria-label="A handwritten 6 rotated by 15 degrees is still a 6, so the augmentation is safe. Rotated by 180 degrees it reads as a 9, so the label breaks."><title>A handwritten 6 rotated by 15 degrees is still a 6, so the augmentation is safe. Rotated by 180 degrees it reads as a 9, so the label breaks.</title><desc>A small turn keeps the label; a half turn turns a 6 into a 9 and breaks it.</desc>
<defs><marker id="b0305c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0305d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Does the label survive?</text>
<rect class="bx" x="20" y="40" width="60" height="60" rx="5"/><text class="s" x="50" y="74.2" text-anchor="middle"></text>
<text class="l" x="50" y="78" text-anchor="middle">6</text>
<line class="lo" x1="84" y1="62" x2="180" y2="62" marker-end="url(#b0305c)"/>
<text class="s ok" x="132" y="54" text-anchor="middle">rotate 15°</text>
<rect class="bxo" x="184" y="40" width="60" height="60" rx="5"/><text class="s" x="214" y="74.2" text-anchor="middle"></text>
<text class="l" x="214" y="78" text-anchor="middle" transform="rotate(15 214 72)">6</text>
<text class="s ok" x="260" y="66">still a 6: keep</text>
<rect class="bx" x="20" y="130" width="60" height="60" rx="5"/><text class="s" x="50" y="164.2" text-anchor="middle"></text>
<text class="l" x="50" y="168" text-anchor="middle">6</text>
<line class="lw" x1="84" y1="152" x2="180" y2="152" marker-end="url(#b0305d)"/>
<text class="s wa" x="132" y="144" text-anchor="middle">rotate 180°</text>
<rect class="bxw" x="184" y="130" width="60" height="60" rx="5"/><text class="s" x="214" y="164.2" text-anchor="middle"></text>
<text class="l" x="214" y="168" text-anchor="middle" transform="rotate(180 214 162)">6</text>
<text class="s wa" x="260" y="156">reads as 9:</text>
<text class="s wa" x="260" y="174">label broken, drop it</text>
<text class="s m" x="20" y="222">RandomRotation(degrees=15) is safe for digits</text>
<text class="s m" x="20" y="242">flip a car: still a car, also safe</text>
</svg>
<figcaption>A small turn keeps the label; a half turn turns a 6 into a 9 and breaks it.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="One image becomes five random views. The model predicts on each, giving p1 to p5, and the five predictions are averaged."><title>One image becomes five random views. The model predicts on each, giving p1 to p5, and the five predictions are averaged.</title><desc>TTA averages the model's guesses over five views: a small accuracy gain for five times the compute.</desc>
<defs><marker id="b0305e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0305f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Test-time augmentation: 5 views</text>
<rect class="bxa" x="20" y="110" width="80" height="40" rx="5"/><text class="s" x="60" y="134.2" text-anchor="middle">image</text>
<path class="ln" d="M100,130 C120,130 120,54 140,54" marker-end="url(#b0305e)"/>
<rect class="bx" x="142" y="40" width="90" height="28" rx="5"/><text class="s" x="187" y="58.2" text-anchor="middle">view 1</text>
<line class="ln" x1="232" y1="54" x2="250" y2="54" marker-end="url(#b0305e)"/>
<rect class="bxa" x="252" y="40" width="70" height="28" rx="5"/><text class="s" x="287" y="58.2" text-anchor="middle">model</text>
<line class="ln" x1="322" y1="54" x2="340" y2="54" marker-end="url(#b0305e)"/>
<rect class="bx" x="342" y="40" width="36" height="28" rx="5"/><text class="mono s" x="360" y="58.2" text-anchor="middle">p1</text>
<path class="la" d="M378,54 C398,54 398,130 416,130" marker-end="url(#b0305f)"/>
<path class="ln" d="M100,130 C120,130 120,90 140,90" marker-end="url(#b0305e)"/>
<rect class="bx" x="142" y="76" width="90" height="28" rx="5"/><text class="s" x="187" y="94.2" text-anchor="middle">view 2</text>
<line class="ln" x1="232" y1="90" x2="250" y2="90" marker-end="url(#b0305e)"/>
<rect class="bxa" x="252" y="76" width="70" height="28" rx="5"/><text class="s" x="287" y="94.2" text-anchor="middle">model</text>
<line class="ln" x1="322" y1="90" x2="340" y2="90" marker-end="url(#b0305e)"/>
<rect class="bx" x="342" y="76" width="36" height="28" rx="5"/><text class="mono s" x="360" y="94.2" text-anchor="middle">p2</text>
<path class="la" d="M378,90 C398,90 398,130 416,130" marker-end="url(#b0305f)"/>
<path class="ln" d="M100,130 C120,130 120,126 140,126" marker-end="url(#b0305e)"/>
<rect class="bx" x="142" y="112" width="90" height="28" rx="5"/><text class="s" x="187" y="130.2" text-anchor="middle">view 3</text>
<line class="ln" x1="232" y1="126" x2="250" y2="126" marker-end="url(#b0305e)"/>
<rect class="bxa" x="252" y="112" width="70" height="28" rx="5"/><text class="s" x="287" y="130.2" text-anchor="middle">model</text>
<line class="ln" x1="322" y1="126" x2="340" y2="126" marker-end="url(#b0305e)"/>
<rect class="bx" x="342" y="112" width="36" height="28" rx="5"/><text class="mono s" x="360" y="130.2" text-anchor="middle">p3</text>
<path class="la" d="M378,126 C398,126 398,130 416,130" marker-end="url(#b0305f)"/>
<path class="ln" d="M100,130 C120,130 120,162 140,162" marker-end="url(#b0305e)"/>
<rect class="bx" x="142" y="148" width="90" height="28" rx="5"/><text class="s" x="187" y="166.2" text-anchor="middle">view 4</text>
<line class="ln" x1="232" y1="162" x2="250" y2="162" marker-end="url(#b0305e)"/>
<rect class="bxa" x="252" y="148" width="70" height="28" rx="5"/><text class="s" x="287" y="166.2" text-anchor="middle">model</text>
<line class="ln" x1="322" y1="162" x2="340" y2="162" marker-end="url(#b0305e)"/>
<rect class="bx" x="342" y="148" width="36" height="28" rx="5"/><text class="mono s" x="360" y="166.2" text-anchor="middle">p4</text>
<path class="la" d="M378,162 C398,162 398,130 416,130" marker-end="url(#b0305f)"/>
<path class="ln" d="M100,130 C120,130 120,198 140,198" marker-end="url(#b0305e)"/>
<rect class="bx" x="142" y="184" width="90" height="28" rx="5"/><text class="s" x="187" y="202.2" text-anchor="middle">view 5</text>
<line class="ln" x1="232" y1="198" x2="250" y2="198" marker-end="url(#b0305e)"/>
<rect class="bxa" x="252" y="184" width="70" height="28" rx="5"/><text class="s" x="287" y="202.2" text-anchor="middle">model</text>
<line class="ln" x1="322" y1="198" x2="340" y2="198" marker-end="url(#b0305e)"/>
<rect class="bx" x="342" y="184" width="36" height="28" rx="5"/><text class="mono s" x="360" y="202.2" text-anchor="middle">p5</text>
<path class="la" d="M378,198 C398,198 398,130 416,130" marker-end="url(#b0305f)"/>
<rect class="bxo" x="418" y="112" width="52" height="36" rx="5"/><text class="s" x="444" y="134.2" text-anchor="middle">mean</text>
<text class="s ok" x="20" y="240">+1–2% accuracy, no retraining</text>
<text class="s wa" x="20" y="260">cost: 5 forward passes = 5× latency</text>
</svg>
<figcaption>TTA averages the model's guesses over five views: a small accuracy gain for five times the compute.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="Two cumulative curves for age, train and production. The largest vertical gap between them is the KS statistic. Below, the PSI scale: under 0.1 no drift, 0.1 to 0.2 moderate, over 0.2 significant."><title>Two cumulative curves for age, train and production. The largest vertical gap between them is the KS statistic. Below, the PSI scale: under 0.1 no drift, 0.1 to 0.2 moderate, over 0.2 significant.</title><desc>KS measures the widest gap between the two cumulative curves; PSI bands say how worried to be.</desc>
<text class="h" x="20" y="22">KS statistic = biggest CDF gap</text>
<line class="ln" x1="50" y1="200" x2="450" y2="200"/>
<line class="ln" x1="50" y1="200" x2="50" y2="40"/>
<path class="la" d="M50.0,199.8 L54.0,199.7 L58.0,199.7 L62.0,199.6 L66.0,199.5 L70.0,199.4 L74.0,199.2 L78.0,199.1 L82.0,198.9 L86.0,198.6 L90.0,198.3 L94.0,198.0 L98.0,197.6 L102.0,197.1 L106.0,196.6 L110.0,196.0 L114.0,195.3 L118.0,194.4 L122.0,193.5 L126.0,192.5 L130.0,191.3 L134.0,190.0 L138.0,188.5 L142.0,186.9 L146.0,185.1 L150.0,183.2 L154.0,181.0 L158.0,178.7 L162.0,176.2 L166.0,173.5 L170.0,170.6 L174.0,167.6 L178.0,164.4 L182.0,161.0 L186.0,157.4 L190.0,153.7 L194.0,149.9 L198.0,145.9 L202.0,141.9 L206.0,137.7 L210.0,133.5 L214.0,129.3 L218.0,125.0 L222.0,120.7 L226.0,116.5 L230.0,112.3 L234.0,108.1 L238.0,104.1 L242.0,100.1 L246.0,96.3 L250.0,92.6 L254.0,89.0 L258.0,85.6 L262.0,82.4 L266.0,79.4 L270.0,76.5 L274.0,73.8 L278.0,71.3 L282.0,69.0 L286.0,66.8 L290.0,64.9 L294.0,63.1 L298.0,61.5 L302.0,60.0 L306.0,58.7 L310.0,57.5 L314.0,56.5 L318.0,55.6 L322.0,54.7 L326.0,54.0 L330.0,53.4 L334.0,52.9 L338.0,52.4 L342.0,52.0 L346.0,51.7 L350.0,51.4 L354.0,51.1 L358.0,50.9 L362.0,50.8 L366.0,50.6 L370.0,50.5 L374.0,50.4 L378.0,50.3 L382.0,50.3 L386.0,50.2 L390.0,50.2 L394.0,50.1 L398.0,50.1 L402.0,50.1 L406.0,50.1 L410.0,50.0 L414.0,50.0 L418.0,50.0 L422.0,50.0 L426.0,50.0 L430.0,50.0 L434.0,50.0 L438.0,50.0 L442.0,50.0 L446.0,50.0 L450.0,50.0"/>
<path class="lw dash" d="M50.0,200.0 L54.0,200.0 L58.0,200.0 L62.0,200.0 L66.0,200.0 L70.0,200.0 L74.0,200.0 L78.0,200.0 L82.0,200.0 L86.0,199.9 L90.0,199.9 L94.0,199.9 L98.0,199.9 L102.0,199.8 L106.0,199.8 L110.0,199.7 L114.0,199.7 L118.0,199.6 L122.0,199.5 L126.0,199.4 L130.0,199.2 L134.0,199.1 L138.0,198.9 L142.0,198.6 L146.0,198.3 L150.0,198.0 L154.0,197.6 L158.0,197.1 L162.0,196.6 L166.0,196.0 L170.0,195.3 L174.0,194.4 L178.0,193.5 L182.0,192.5 L186.0,191.3 L190.0,190.0 L194.0,188.5 L198.0,186.9 L202.0,185.1 L206.0,183.2 L210.0,181.0 L214.0,178.7 L218.0,176.2 L222.0,173.5 L226.0,170.6 L230.0,167.6 L234.0,164.4 L238.0,161.0 L242.0,157.4 L246.0,153.7 L250.0,149.9 L254.0,145.9 L258.0,141.9 L262.0,137.7 L266.0,133.5 L270.0,129.3 L274.0,125.0 L278.0,120.7 L282.0,116.5 L286.0,112.3 L290.0,108.1 L294.0,104.1 L298.0,100.1 L302.0,96.3 L306.0,92.6 L310.0,89.0 L314.0,85.6 L318.0,82.4 L322.0,79.4 L326.0,76.5 L330.0,73.8 L334.0,71.3 L338.0,69.0 L342.0,66.8 L346.0,64.9 L350.0,63.1 L354.0,61.5 L358.0,60.0 L362.0,58.7 L366.0,57.5 L370.0,56.5 L374.0,55.6 L378.0,54.7 L382.0,54.0 L386.0,53.4 L390.0,52.9 L394.0,52.4 L398.0,52.0 L402.0,51.7 L406.0,51.4 L410.0,51.1 L414.0,50.9 L418.0,50.8 L422.0,50.6 L426.0,50.5 L430.0,50.4 L434.0,50.3 L438.0,50.3 L442.0,50.2 L446.0,50.2 L450.0,50.1"/>
<line class="ln" x1="246" y1="96.2806" x2="246" y2="153.719"/>
<text class="s" x="240" y="77" text-anchor="end">max gap = KS</text>
<line class="ln" x1="216" y1="81.5" x2="244" y2="93.5"/>
<text class="s ac" x="82" y="107">train age</text>
<text class="s wa" x="330" y="140">prod age</text>
<text class="s m" x="44" y="54" text-anchor="end">1</text>
<text class="s m" x="44" y="204" text-anchor="end">0</text>
<text class="s m" x="250" y="220" text-anchor="middle">age →</text>
<text class="s m" x="20" y="250">PSI:</text>
<rect class="bxo" x="60" y="238" width="120" height="18" rx="0"/>
<rect class="bx" x="180" y="238" width="120" height="18" rx="0"/>
<rect class="bxw" x="300" y="238" width="150" height="18" rx="0"/>
<text class="s ok" x="120" y="251" text-anchor="middle">&lt; 0.1 none</text>
<text class="s m" x="240" y="251" text-anchor="middle">0.1–0.2 mod</text>
<text class="s wa" x="375" y="251" text-anchor="middle">&gt; 0.2 act</text>
</svg>
<figcaption>KS measures the widest gap between the two cumulative curves; PSI bands say how worried to be.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="Data passes three gates before training: schema checks stop missing columns, wrong types and nulls; drift checks stop changed statistics; a label audit stops wrong labels. Only data that passes all three reaches training."><title>Data passes three gates before training: schema checks stop missing columns, wrong types and nulls; drift checks stop changed statistics; a label audit stops wrong labels. Only data that passes all three reaches training.</title><desc>Three gates in a row, each stopping a different kind of bad data before training.</desc>
<defs><marker id="b0305g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0305h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Gates before training</text>
<rect class="bx" x="20" y="36" width="150" height="34" rx="5"/><text class="s" x="95" y="57.2" text-anchor="middle">load_data</text>
<line class="la" x1="95" y1="70" x2="95" y2="84" marker-end="url(#b0305g)"/>
<rect class="bxa" x="20" y="86" width="150" height="34" rx="5"/><text class="s" x="95" y="107.2" text-anchor="middle">1 schema</text>
<line class="la" x1="95" y1="120" x2="95" y2="134" marker-end="url(#b0305g)"/>
<line class="lw dash" x1="170" y1="103" x2="240" y2="103" marker-end="url(#b0305h)"/>
<rect class="bxw" x="242" y="86" width="218" height="34" rx="4"/>
<text class="s wa" x="250" y="100">stop: missing cols,</text>
<text class="s wa" x="250" y="115">      wrong types, nulls</text>
<rect class="bxa" x="20" y="136" width="150" height="34" rx="5"/><text class="s" x="95" y="157.2" text-anchor="middle">2 drift</text>
<line class="la" x1="95" y1="170" x2="95" y2="184" marker-end="url(#b0305g)"/>
<line class="lw dash" x1="170" y1="153" x2="240" y2="153" marker-end="url(#b0305h)"/>
<rect class="bxw" x="242" y="136" width="218" height="34" rx="4"/>
<text class="s wa" x="250" y="150">stop: same shape,</text>
<text class="s wa" x="250" y="165">      new statistics</text>
<rect class="bxa" x="20" y="186" width="150" height="34" rx="5"/><text class="s" x="95" y="207.2" text-anchor="middle">3 label audit</text>
<line class="la" x1="95" y1="220" x2="95" y2="234" marker-end="url(#b0305g)"/>
<line class="lw dash" x1="170" y1="203" x2="240" y2="203" marker-end="url(#b0305h)"/>
<rect class="bxw" x="242" y="186" width="218" height="34" rx="4"/>
<text class="s wa" x="250" y="200">stop: normal rows,</text>
<text class="s wa" x="250" y="215">      wrong labels</text>
<rect class="bxo" x="20" y="236" width="150" height="34" rx="5"/><text class="s" x="95" y="257.2" text-anchor="middle">train</text>
<text class="s m" x="20" y="300">each gate catches a different problem</text>
</svg>
<figcaption>Three gates in a row, each stopping a different kind of bad data before training.</figcaption>
</figure>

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
