# Data and training

## What is actually in the dataset

The [Bitext support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) is small but not clean. These are the counts from the download:

| Thing | Value |
|---|---:|
| rows | 26,872 |
| intents | 27 |
| categories | 11 in the data (the card says 10) |
| columns | `flags`, `instruction`, `category`, `intent`, `response` |
| rows per intent | 950 to 1,000 |
| exact duplicate instructions | 2,237 |
| duplicates after normalizing case and punctuation | 2,862 |
| test rows with a train near-twin at cosine ≥ 0.99 | 15.8% |
| median similarity to the closest train row | 0.915 |
| license | CDLA-Sharing-1.0 |

The category mismatch is a small lesson: the card is documentation, the data is the truth. Your data card should say 11 and link the check that produced it.

The near-duplicates are the big lesson. A random split puts paraphrases of the same generated template on both sides, so a hold-out score is partly a memory test. You do not have to fix that (the dataset is what it is), but you have to **report** it, or your 99% is a lie you told yourself.

## The split that tells the truth

One random split for development, plus two locked sets that are never trained on:

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Bar chart comparing macro-F1 of a word n-gram model and a character n-gram model on the clean split, on text with 8 percent typos, and with spaces removed. The character model keeps its score under typos and missing spaces; the word model collapses.">
<text class="h" x="16" y="20">Same split, two models</text>
<rect class="bxa" x="300" y="10" width="12" height="12" rx="2"/>
<text class="s" x="318" y="21">word</text>
<rect class="bxo" x="360" y="10" width="12" height="12" rx="2"/>
<text class="s" x="378" y="21">char</text>
<line class="gr" x1="45" y1="45" x2="460" y2="45"/>
<line class="gr" x1="45" y1="125" x2="460" y2="125"/>
<line class="gr" x1="45" y1="205" x2="460" y2="205"/>
<text class="s m" x="38" y="49" text-anchor="end">1.0</text>
<text class="s m" x="38" y="129" text-anchor="end">0.5</text>
<text class="s m" x="38" y="209" text-anchor="end">0</text>
<rect class="bxa" x="82" y="45.8" width="24" height="159.2" rx="2"/>
<text class="s mono m" x="94" y="42" text-anchor="middle">.995</text>
<rect class="bxo" x="114" y="45.3" width="24" height="159.7" rx="2"/>
<text class="s mono m" x="126" y="42" text-anchor="middle">.998</text>
<rect class="bxa" x="217" y="95.1" width="24" height="109.9" rx="2"/>
<text class="s mono m" x="229" y="91" text-anchor="middle">.687</text>
<rect class="bxo" x="249" y="48.8" width="24" height="156.2" rx="2"/>
<text class="s mono m" x="261" y="45" text-anchor="middle">.977</text>
<rect class="bxa" x="352" y="195.2" width="24" height="9.8" rx="2"/>
<text class="s mono m" x="364" y="191" text-anchor="middle">.061</text>
<rect class="bxo" x="384" y="45.6" width="24" height="159.4" rx="2"/>
<text class="s mono m" x="396" y="42" text-anchor="middle">.996</text>
<text class="s" x="110" y="228" text-anchor="middle">clean</text>
<text class="s" x="245" y="228" text-anchor="middle">typos 8%</text>
<text class="s" x="380" y="228" text-anchor="middle">no spaces</text>
<text class="s m" x="16" y="250">macro-F1, 20% test split, seed 42</text>
</svg>
<figcaption>Both models look perfect on clean text. Only the character model survives messy text, and only it is worth shipping.</figcaption>
</figure>

```python
import hashlib, json, numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_parquet("data/raw/tickets.parquet")
rng = np.random.default_rng(42)

# 1. five intents are held out entirely: a new intent in production is a real event
held = sorted(rng.choice(sorted(df.intent.unique()), 5, replace=False))
json.dump(held, open("data/held_out_intents.json", "w"))
base, unseen = df[~df.intent.isin(held)], df[df.intent.isin(held)]

# 2. ordinary stratified split on the rest
train, rest = train_test_split(base, test_size=.20, stratify=base.intent, random_state=42)
val, test = train_test_split(rest, test_size=.50, stratify=rest.intent, random_state=42)
```

Then the hard set, derived from test only (never from train):

```python
import random, string

def typo(text, rng, p=.08):
    out = []
    for ch in text:
        r = rng.random()
        if ch.isalpha() and r < p:
            out.append(rng.choice(string.ascii_lowercase))
        elif ch.isalpha() and r < 2 * p:
            out.append(ch + rng.choice(string.ascii_lowercase))
        else:
            out.append(ch)
    return "".join(out)

rng = random.Random(0)
test.assign(instruction=test.instruction.map(lambda t: typo(t, rng))).to_parquet("data/hard_typo.parquet")
test.assign(instruction=test.instruction.str.replace(" ", "", regex=False)).to_parquet("data/hard_nospace.parquet")
test.assign(instruction=test.instruction.str[:20]).to_parquet("data/hard_cut20.parquet")
unseen.to_parquet("data/unseen.parquet")
```

and a hash lock so nobody "just regenerates" the test set after tuning on it:

```python
def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

LOCKED = ["data/processed/test.parquet", "data/hard_typo.parquet",
          "data/hard_nospace.parquet", "data/hard_cut20.parquet", "data/unseen.parquet"]
json.dump({p: sha256(p) for p in LOCKED}, open("data/splits.json", "w"), indent=1)

def assert_locked():                       # called at the start of every eval
    locks = json.load(open("data/splits.json"))
    for path, want in locks.items():
        if sha256(path) != want:
            raise SystemExit(f"{path} changed. The locked test set is one-shot.")
```

## Validate, then version

The validator is deliberately boring. It fails loudly and prints the offending values.

```python
def errors(df, expected_intents):
    e = []
    if df.isna().any().any():
        e.append(f"nulls: {df.isna().sum().to_dict()}")
    if (df.instruction.str.strip() == "").any():
        e.append("empty instruction")
    unknown = set(df.intent) - expected_intents
    if unknown:
        e.append(f"unknown intents: {sorted(unknown)}")
    if df.instruction.str.len().max() > 200:
        e.append(f"instruction too long: {df.instruction.str.len().max()}")
    if df.duplicated(subset=["instruction"]).mean() > 0.10:
        e.append(f"duplicate rate {df.duplicated(subset=['instruction']).mean():.1%} > 10%")
    return e
```

`dvc.yaml` ties it together. The lock file records the hashes, the remote keeps the data out of git:

```yaml
stages:
  ingest:
    cmd: python -m src.ingest
    outs: [data/raw/tickets.parquet, data/raw/tickets.sha256]
  validate:
    cmd: python -m src.validate
    deps: [data/raw/tickets.parquet]
    outs: [data/validated.parquet]
  split:
    cmd: python -m src.split
    deps: [data/validated.parquet]
    outs:
      - data/processed/train.parquet
      - data/processed/val.parquet
      - data/processed/test.parquet
      - data/hard_typo.parquet
      - data/hard_nospace.parquet
      - data/hard_cut20.parquet
      - data/unseen.parquet
      - data/splits.json
```

```bash
dvc init && dvc remote add -d store /srv/dvc-store   # or an S3 bucket
dvc repro split && dvc push
```

The reviewer's proof is `git clone && dvc pull && dvc repro split` on a machine that has never seen the CSV.

## Experiments

Every run logs the parameters, the data hash, the git SHA, the four scores and the artifacts. The registry entry is the same run, promoted.

```python
import mlflow, mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

def build(C):
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True),
        LogisticRegression(max_iter=1200, C=C))

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("bitebridge-triage")
with mlflow.start_run() as run:
    model = build(C=4).fit(train.instruction, train.intent)
    metrics = {name: macro_f1(model, part) for name, part in SETS.items()}
    mlflow.log_params({"model": "char-2-4gram-lr", "C": 4, "data": data_hash(), "git": git_sha()})
    mlflow.log_metrics(metrics)
    mlflow.sklearn.log_model(model, "model", registered_model_name="bitebridge-triage")
```

The run table, with the numbers that matter:

| Run | Model | clean | typos | no spaces | cut 20 | unseen | decision |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | majority class | 0.003 | 0.003 | 0.003 | 0.003 | 0.000 | baseline only |
| 2 | word 1-2 grams + LR | 0.995 | 0.687 | 0.061 | 0.516 | 0.000 | rejected |
| 3 | char 2-4 grams + LR, C=4 | **0.998** | **0.977** | **0.996** | 0.527 | 0.000 | **shipped** |
| 4 | char 2-4 grams + LR, C=0.5 | 0.996 | 0.971 | 0.992 | 0.512 | 0.000 | rejected: no better |

Run 3 wins, and not because of the clean column: it beats run 2 by 0.003 there. It wins because real tickets are messy.

## Calibration and the abstain decision

Confidence is not decoration. It decides who gets a ticket.

| Input | accuracy | mean max prob | share below 0.6 | accuracy when ≥ 0.6 | coverage |
|---|---:|---:|---:|---:|---:|
| clean test | 0.998 | 0.972 | 0.5% | 1.000 | 99.5% |
| cut to 20 chars | 0.515 | 0.494 | 62.8% | 0.863 | 37.2% |
| cut to 10 chars | 0.195 | 0.283 | 87.5% | 0.741 | 12.5% |

On truncated tickets the model is right half the time overall, but 86% right when it is confident. Abstaining below 0.6 drops 63% of short tickets, keeps 62% of the correct answers, and the ones it keeps are far more trustworthy. That trade is worth it for the expensive intents and is exactly the kind of decision the cost matrix in M0 exists for.

The service rule:

```python
def triage(text):
    p = model.predict_proba([text])[0]
    i = int(p.argmax())
    if len(text) < 12 or p[i] < 0.40:
        return {"intent": "unknown", "confidence": float(p[i]), "route_to": "human_queue"}
    return {"intent": str(model.classes_[i]), "confidence": float(p[i]), "route_to": "agent"}
```

Only one natural test ticket is shorter than 12 characters, so the length rule is tested on truncated fixtures, not on the natural data. That is a test-design detail worth writing down.

## The gate

```python
GATES = {"clean": .95, "typo": .90, "nospace": .90, "worst_intent": .80, "cut20_confident": .85}

def gate(m):
    bad = [f"{k}: {m[k]:.3f} < {v}" for k, v in GATES.items() if m[k] < v]
    print("\n".join(bad) if bad else "gate: pass")
    return 1 if bad else 0
```

Each gate has a reason:

- `clean ≥ 0.95` - the model still does the easy job.
- `typo ≥ 0.90` - it survives real typing.
- `nospace ≥ 0.90` - it survives pasted text.
- `worst_intent ≥ 0.80` - no intent is abandoned. On the clean set the worst intent is 0.992, so this only catches a future regression.
- `cut20_confident ≥ 0.85` - when a short ticket does get a label, it is usually right (measured 0.863). This is precision on the covered part, not accuracy over everything.

The 20-character set is **reported, not gated** on macro-F1: 0.527 is the honest number, its worst intent is 0.156, and no classifier fixes a ticket with the useful words cut off. The mitigation is the abstain rule, which is what the last gate measures.

The gate is a ratchet: when you improve a number, raise the floor in the same PR.

## The model card

```markdown
# Model card: bitebridge-triage v1
- Intended use: route English food-delivery support tickets to one of 27 intents,
  and decide agent vs human queue. Decision support, not auto-reply.
- Not for: other domains, non-English, legal or refund decisions without a human.
- Data: Bitext support dataset (CDLA-Sharing-1.0), 26,872 rows, 27 intents.
- Metrics (20% test): clean macro-F1 0.998; 8% typos 0.977; no spaces 0.996;
  cut to 20 chars 0.527 (but 0.863 accuracy when confidence >= 0.6).
- Known limits: 0 accuracy on intents never seen in training; short tickets are weak;
  near-duplicates inflate the clean number.
- Version: v1, registered 2026-12-21, source char-2-4gram-lr C=4.
```
