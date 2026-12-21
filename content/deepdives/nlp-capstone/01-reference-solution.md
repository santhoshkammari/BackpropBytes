# Reference solution: a working complaint triage pipeline

The starter in `solution/` is the smallest complete version of the capstone: 772
lines of Python (including the CLI) and 30 tests. It runs on CPU with `numpy`, and
every stage prints a number you can check.

It is a reference, not a product. The models are small on purpose; what matters is
the shape: offsets, a frozen split, a baseline, span-level scoring, grounded text,
a guard, and honest reporting.

## Run it

```bash
cd content/deepdives/nlp-capstone/solution
pip install -r requirements.txt
make test     # 30 passed
make demo     # every stage on data/sample.jsonl
```

The sample is **synthetic**: 40 written complaints, 4 products. The demo numbers
prove the wiring works. They say nothing about how well this would do on real data.

## What is in the folder

| File | Lines | What it does |
| --- | ---: | --- |
| `complaints/text.py` | 106 | Tokens and sentence spans on the raw string; PII spans and redaction. |
| `complaints/data.py` | 66 | CSV/JSONL loading, near-duplicate removal, chronological split. |
| `complaints/route.py` | 149 | TF-IDF, multinomial NB, softmax regression, macro-F1, confusion pairs. |
| `complaints/extract.py` | 129 | Rule spans, overlap resolution, BIO, strict/relaxed span scoring. |
| `complaints/brief.py` | 123 | Extractive brief, span QA with abstain, reply draft, number guard, ROUGE-L. |
| `complaints/evaluate.py` | 33 | Bootstrap intervals, paired bootstrap, exact McNemar. |
| `complaints/cli.py` | 161 | `demo` and `triage` commands. |
| `tests/` | 216 | 30 tests, one file per module. |
| `data/sample.jsonl` | 40 | Synthetic complaints. |

## The pipeline in one picture

```mermaid
flowchart TD
  R["sample.jsonl"] --> D["dedupe + time split"]
  D --> T["TF-IDF"]
  T --> NB["naive Bayes"]
  T --> SM["softmax regression"]
  R --> X["extract spans"]
  X --> B["brief"]
  X --> Q["QA with evidence"]
  X --> G["draft reply"]
  G --> H["number guard"]
  NB --> M["macro-F1, intervals"]
  SM --> M
  B --> S["ROUGE-L, faithfulness"]
  Q --> S
  H --> S
```

## 1. Text first, offsets always

Every span the pipeline returns is `(start, end)` in the **raw** string. That is what
lets the UI highlight the exact words, and what lets you check an extraction against
the source by slicing: `text[start:end]`.

Cleaning that changes the length is a separate function used only for display:

```python
def display(text: str) -> str:
    """A readable copy for showing: NFKC, one space, no control characters.
    Do not use it to index the original; it can change the length."""
    t = unicodedata.normalize("NFKC", text).replace("\u00a0", " ")
    return re.sub(r"[ \t\r\f\v]+", " ", t).strip()
```

The sentence splitter is a heuristic that knows about `U.S.`, initials and decimal
points. It is good enough to prove the interface; in production you use PySBD or
spaCy's segmenter and keep the same `(start, end)` contract.

PII redaction is also offset-based, with the kind kept for the audit log:

```python
PII = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?:\+1[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}\b")),
    ...
]
```

The CFPB already scrubs its narratives, but a pipeline must not trust its input:
you add logs, pasted emails, or a different vendor and the assumption is gone.

## 2. Split by time, dedupe first

```python
def time_split(records, test_frac=0.3):
    rows = sorted(records, key=lambda r: (r.date_received, r.complaint_id))
    cut = max(1, int(len(rows) * (1 - test_frac)))
    return rows[:cut], rows[cut:]
```

Two lines of code, two of the most common sources of fake scores:

- **A random split leaks.** The same company, the same complaint template, or the same
  event appears on both sides. Your test set is then not "new complaints".
- **Duplicates leak too.** Near repeats are removed by comparing normalised text inside
  a bucket of shared prefixes, so it stays cheap. On the sample, 40 written rows become 39.

## 3. Route: TF-IDF, then two classifiers

The vectoriser is from scratch, which is useful because you can see every step:

- counts of unigrams and bigrams,
- `tf = 1 + log(count)` (sublinear), then `idf = log((1 + n) / (1 + df)) + 1`,
- each row scaled to unit L2 length.

Then multinomial naive Bayes (`log P(w | c)` plus the log prior) and softmax regression
(`P = softmax(XW + b)`, trained with full-batch gradient descent). Neither is the point;
they establish the comparison.

The metrics are the point:

| Metric | Why it is there |
| --- | --- |
| Macro-F1 | Every class counts once. Accuracy hides a rare product queue. |
| Per-class P/R/F1 | Tells you *which* queue is broken. |
| Confusion pairs | "Credit card charged twice" vs "Money transfer stuck" is the usual overlap. |
| Bootstrap CI | A score on 12 test rows is a range, not a number. |
| McNemar | Paired test: did the encoder fix different rows, or the same ones it already got right? |

On the synthetic sample, naive Bayes and softmax both reach macro-F1 **1.000** against
a majority baseline of **0.038**. Ignore the 1.000: the templates make the classes easy
to separate. It only proves the training and scoring code is correct.

## 4. Extract: rules, spans, BIO, two scores

`extract()` produces candidate spans from money and date regexes, company and product
gazetteers built on the train split, and demand cues. Candidates are sorted by
specificity and priority and overlaps are dropped, so the output is a clean span list.
Those spans convert to BIO tags, which is exactly the input a CRF or token-classifier
would need later.

Scoring is span-level, and the two modes answer different questions:

<figure class="dg">
<svg viewBox="0 0 520 230" role="img" aria-label="Two span comparisons. In the first, a gold span of $450 and a predicted $45 overlap, so relaxed counts a hit and strict does not. In the second, both spans are March 3, 2025, so both modes count a hit.">
<text class="h" x="20" y="24">Strict asks for the exact span. Relaxed asks for overlap.</text>
<text class="s m" x="20" y="52">gold</text>
<rect class="bxo" x="90" y="34" width="90" height="24" rx="4"/>
<text class="s mono" x="135" y="51" text-anchor="middle">$450</text>
<text class="s m" x="20" y="84">pred</text>
<rect class="bxa" x="90" y="66" width="66" height="24" rx="4"/>
<text class="s mono" x="123" y="83" text-anchor="middle">$45</text>
<path class="lo" d="M90,100 H180"/>
<text class="s ok" x="190" y="104">relaxed hit · strict miss</text>
<text class="s m" x="20" y="146">gold</text>
<rect class="bxo" x="90" y="128" width="150" height="24" rx="4"/>
<text class="s mono" x="165" y="145" text-anchor="middle">March 3, 2025</text>
<text class="s m" x="20" y="178">pred</text>
<rect class="bxa" x="90" y="160" width="150" height="24" rx="4"/>
<text class="s mono" x="165" y="177" text-anchor="middle">March 3, 2025</text>
<path class="lo" d="M90,194 H240"/>
<text class="s ok" x="250" y="198">both hit</text>
</svg>
<figcaption>A boundary error is visible only when you print both scores: relaxed hides it, strict exposes it.</figcaption>
</figure>

The demo makes this concrete. Overall strict F1 is **0.769** and relaxed F1 is **1.000**.
The whole gap is one type:

| Type | Strict F1 | Relaxed F1 | What it means |
| --- | ---: | ---: | --- |
| COMPANY | 1.000 | 1.000 | Exact match |
| DATE | 1.000 | 1.000 | Exact match |
| MONEY | 1.000 | 1.000 | Exact match |
| PRODUCT | 1.000 | 1.000 | Exact match |
| DEMAND | 0.000 | 0.522 | Found, but the span runs to the end of the sentence |

That is the right diagnosis: detection is fine, the boundary definition is not.
The fix is to decide what a `DEMAND` span *is* (the cue phrase? the whole clause? the
requested action?), write it in the annotation guideline, and re-label. No model needed.

## 5. Brief, answer, draft, guard

Four small pieces, each with one rule:

- **Brief** (`make_brief`): rank sentences by key-term coverage, extracted-fact hits and
  position; keep the top three in their original order; return each sentence with its span.
- **QA** (`answer`): map the question to a fact type, return the first matching span with
  evidence, or `None`. An unknown question type also returns `None`. Abstaining is a feature.
- **Draft** (`draft_reply`): a template filled only from extracted facts.
- **Guard** (`guard`): split the draft into sentences, collect every number and date, and
  drop any sentence whose numbers are not all present in the source.

```python
def guard(draft: str, source: str) -> tuple[str, list[str]]:
    """Drop every draft sentence that states a number or date not present in the source."""
    def numbers(s: str) -> set[str]:
        return {re.sub(r"[,$\s]", "", m.group()) for m in NUMBER.finditer(s)}

    src = numbers(source)
    kept, dropped = [], []
    for s in re.split(r"(?<=[.!?])\s+", draft.strip()):
        if numbers(s) <= src:
            kept.append(s)
        else:
            dropped.append(s)
    return " ".join(kept), dropped
```

The demo plants `A $9,999 fee was charged twice.` in the draft. The guard drops exactly
that sentence and keeps the rest. That is a testable property, unlike "the model should
be careful".

The brief is scored two ways: ROUGE-L against hand-written references, and
faithfulness (share of brief sentences that contain at least one extracted fact).
The example brief for complaint 9020 scores ROUGE-L **0.507** and faithfulness **0.667**:
one of its three sentences has no extracted fact, which is an honest hit to report,
not something to round away.

## 6. The demo numbers, and how to read them

| Stage | Metric | Value | Read it as |
| --- | --- | ---: | --- |
| Routing | Majority macro-F1 | 0.038 | The floor |
| Routing | Naive Bayes / softmax | 1.000 / 1.000 | Synthetic data; proves plumbing only |
| Extraction | Strict span F1 | 0.769 | Boundary errors on DEMAND |
| Extraction | Relaxed span F1 | 1.000 | Every entity was found and typed right |
| QA | Answer accuracy | 1.000 (20 questions) | Easy fixture |
| QA | Abstain precision | 1.000 (4 cases) | It says "not stated" when the span is absent |
| Brief | ROUGE-L | 0.541 (6 references) | A smoke test, not a result |
| Brief | Faithfulness | 0.667 (example) | Needs sentence-level grounding |
| Guard | Unsupported numbers kept | 0 of 1 | The planted number was dropped |
| Tests | Passing | 30 | Every module has a test |

The pattern to copy: a table where every row says what it *does not* prove.

## 7. From the starter to the real project

| Here | At full scale | Why |
| --- | --- | --- |
| Dense TF-IDF, 2,000 features | Sparse `TfidfVectorizer`, `min_df=2` | Memory: 5,000 × 2,000 dense is already 40 MB |
| NB / softmax in numpy | Linear SVM, then MiniLM / DistilBERT / ModernBERT | Accuracy, and you can actually use context |
| Regex + gazetteer spans | CRF or transformer token classification | Learned boundaries, transfer across domains |
| `[.!?]` sentence splitter | PySBD or spaCy | Abbreviations, lists, legal text |
| Template reply | Small open LLM behind the same guard | Fluency without giving up the check |
| 6 reference briefs | 50+ references, two annotators, adjudication | ROUGE-L is noisy on a handful |
| Synthetic sample | A CFPB snapshot, dated and documented | Real mess: duplicates, drift, missing fields |

## 8. Self-check before you build on it

1. Why is `display()` not allowed to produce offsets?
2. Your encoder beats the baseline by 3 points. What do you need before you claim it is better?
3. A tagger has 0.94 token accuracy and extracts almost nothing. What happened?
4. Strict F1 is much lower than relaxed F1. Is the model wrong, the labels wrong, or the guideline vague?
5. The guard drops a correct sentence. Is that better or worse than keeping a wrong one, and what do you log?
