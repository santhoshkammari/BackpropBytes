# Capstone: complaint triage and grounded briefing

One realistic project for part 08. You take raw consumer complaints, route them,
pull facts out of the text, write a short brief where every sentence points back
to the source, answer questions with evidence or abstain, draft a reply that cannot
invent a number, and report honest scores for each piece.

CPU only. No paid API needed. About 18 hours, in eight milestones. It uses most of
[part 08](../parts/08-nlp-applications.html): the text pipeline, the representation
lineage, the task map, classification, sequence labeling, QA and summarization,
generation, and a bit of classical linguistics in the error analysis.

## The brief

You are the NLP engineer on a consumer-finance support desk. Complaints arrive as
free text, sometimes with a product label, often with a story: a card charged twice,
a transfer stuck, a collector calling about a debt that is not yours.

The desk does not need a chatbot. It needs five things, in this order:

1. **A queue.** Which product team should read this?
2. **Facts.** Company, product, amount, date, and what the customer wants.
3. **A brief.** Three sentences an agent can read in ten seconds, each traceable to the text.
4. **Answers.** "How much is disputed?" → a span, or "not stated".
5. **A draft.** A first reply that never states a number or date that is not in the complaint.

Then it needs the sixth thing that separates a demo from work: **numbers you trust**
per task, with error examples a reviewer can check.

> The complaint is an allegation, not a fact. Your system summarizes what the consumer
> reported, never what "really happened". Say so in the brief and in the model card.

## What you build

| Stage | In | Out | Part 08 section |
| --- | --- | --- | --- |
| 1 Ingest and clean | raw CSV / JSONL | normalised text, character offsets, PII redacted | Text Pipeline |
| 2 Represent | text | TF-IDF counts, encoder vectors | Representation Lineage |
| 3 Route | text | product queue + confidence | Text Classification |
| 4 Extract | text | spans: `MONEY DATE COMPANY PRODUCT DEMAND` | Sequence Labeling & IE |
| 5 Brief | text + spans | 3 sentences, each grounded | Question Answering & Summarization |
| 6 Answer | question + text | span + evidence, or abstain | Question Answering & Summarization |
| 7 Draft | facts | reply, checked by a guard | Generation and MT |
| 8 Score | predictions + references | metrics, intervals, error tables | The Task Map and How It Is Scored |

```mermaid
flowchart LR
  A["Raw complaint"] --> B["Clean, offsets, PII"]
  B --> C["Route to queue"]
  B --> D["Extract spans"]
  D --> E["Grounded brief"]
  D --> F["Span QA"]
  D --> G["Draft reply"]
  G --> H["Number guard"]
  C --> I["Scores and errors"]
  E --> I
  F --> I
  H --> I
```

## The data

**CFPB Consumer Complaint Database** (public domain, US government work).

- Landing page and search: <https://www.consumerfinance.gov/data-research/consumer-complaints/>
- API docs: <https://cfpb.github.io/api/ccdb/> · field reference: <https://cfpb.github.io/api/ccdb/fields.html>
- Bulk CSV: <https://files.consumerfinance.gov/ccdb/complaints.csv.zip>
- Narratives archive (FOIA reading room): <https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/>
- Dated Hugging Face snapshot with narratives: <https://huggingface.co/datasets/Mouwiya/cfpb-consumer-complaints>

Fields you get: `complaint_id, date_received, product, sub_product, issue, sub_issue,
company, state, zip_code, tags, submitted_via, date_sent_to_company,
company_response, timely_response`, and the narrative when the consumer consented.

**The catch that teaches you data provenance:** the CFPB removed consumer narratives
from the live database in September 2026 ([release notes](https://cfpb.github.io/api/ccdb/release-notes.html)).
The bulk file and the API now carry no narrative text. So you use a dated snapshot or
the FOIA archive, and your `DATA.md` must say which one, its date, and how you checked it.
That is the same problem as a production model whose input schema silently changes.

**Ethics and hygiene.** Narratives are opt-in and already scrubbed, but they are still
real people's words. Do not try to re-identify anyone. Never ship raw narratives with
your model. Complaints are unverified allegations. Report on the text, not on companies.

**Split by time, not at random.** Train on older complaints, test on newer ones. A random
split leaks the same company, template or event into both sides and flatters you.
Deduplicate first: near-identical complaints are common.

If you cannot download the data, the same milestones work on any text-plus-label CSV
(the starter includes a synthetic one). The rubric scores the method, not the corpus.

## Starter and reference solution

- Starter code, tests and a synthetic sample: [`solution/`](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/deepdives/nlp-capstone/solution) in this guide.
- Walkthrough of every module and the numbers it produces: [Reference solution](01-reference-solution.html).
- You may start from it, replace it, or ignore it. If you keep it, say what you changed.

## Milestones

Each milestone ends in an artifact and a check, not in "it feels done".

### M0 · Data card (1 h)

- **Do:** pull about 5,000 rows with a narrative. Write `DATA.md`: source URL, date pulled,
  licence, fields, missingness, label counts, duplicate rate, PII policy, split rule.
- **Done when:** the table has a count per product and a sentence on what the data cannot tell you.
- **The trap:** treating the narrative as representative. It is a self-selected subset: people who chose to publish.

### M1 · Text pipeline with offsets (2 h)

- **Do:** normalise for display, keep the raw string for indexing, split sentences,
  tokenise, and redact emails, phones, SSNs, URLs and account numbers. Every returned
  span is an offset in the raw text.
- **Done when:** 25 hand-checked cases, and for each span `raw[start:end] == span.text`.
- **The trap:** normalising first (NFKC, whitespace collapse) and then pointing at the clean string. Offsets shift and every highlight is wrong by a few characters.

### M2 · Baselines before models (2 h)

- **Do:** majority class, then TF-IDF + multinomial naive Bayes, then TF-IDF + logistic regression.
  Report macro-F1, per-class P/R/F1, the confusion pairs, and the confusion matrix.
- **Done when:** one baseline score is written down in `REPORT.md` before you train anything bigger.
- **The trap:** reporting accuracy on 70%-credit-reporting data. It looks like 0.7 and learns nothing.

### M3 · A contextual encoder (3 h)

- **Do:** compare the baseline with embeddings. CPU path: `sentence-transformers/all-MiniLM-L6-v2`
  vectors + logistic regression. GPU path: fine-tune `distilbert-base-uncased` or
  `answerdotai/ModernBERT-base`. Same split as M2.
- **Done when:** both scores are in one table, with a paired bootstrap interval for the
  difference and a McNemar p-value. Then a verdict: better, same, or worse.
- **The trap:** "the transformer is better" without an interval. With 1,500 test rows a 2-point gap can be noise.

### M4 · Span extraction (3 h)

- **Do:** label `MONEY DATE COMPANY PRODUCT DEMAND` in BIO. Start with regex and gazetteers,
  then train a CRF or a token-classification model if time allows.
- **Done when:** you report span-level P/R/F1, **strict** (exact boundary and type) and
  **relaxed** (overlap and type), per type, plus 20 error examples split into boundary errors and type errors.
- **The trap:** token accuracy. `O` is most tokens, so a tagger that predicts only `O` scores 0.9 and extracts nothing.

### M5 · Brief and QA (3 h)

- **Do:** an extractive brief (max 3 sentences) and a fixed set of question templates
  (`how much`, `when`, `which company`, `what product`, `what do they want`) that return a
  span with evidence or `ABSTAIN`.
- **Done when:** ROUGE-L against at least 50 reference briefs you wrote yourself, a faithfulness
  rate (share of brief sentences with a supporting span), and QA accuracy with abstain precision and recall.
- **The trap:** scoring the brief with ROUGE only. A brief can copy a sentence and still miss what the agent needs. Read 20 of them.

### M6 · A draft with a guard (2 h)

- **Do:** template or small-LLM reply, then a verifier: every number and date in the draft must
  appear in the source, or the sentence is dropped. Log what was dropped.
- **Done when:** 30 drafts, zero unsupported numbers after the guard, and a before/after table.
- **The trap:** asking the prompt to "not hallucinate". Prompts are not checks; a program that compares strings is.

### M7 · Package and report (2 h)

- **Do:** a CLI, a `FastAPI` `/triage` endpoint, tests, a model card, and a 2-page `REPORT.md`.
- **Done when:** a clean checkout runs `make demo` and `make test`; every number in the report comes from one command;
  the report has an error-analysis section and a limitations section.
- **The trap:** a notebook with 40 cells and no entry point. Nobody can rerun it, including you in a month.

## Rubric (100 points)

| Area | Pts | Full marks look like |
| --- | ---: | --- |
| Data card and provenance | 10 | Dated source, licence, counts, missingness, dedupe, PII policy, time split, a stated limitation. |
| Text pipeline | 10 | Offsets round-trip on 25 cases; PII redacted; cleaning separate from indexing. |
| Baseline and split discipline | 10 | Majority and linear baseline, one frozen split, no test peeking. |
| Routing | 20 | Macro-F1, per-class table, confusion pairs, interval for the encoder-vs-baseline difference, honest verdict. |
| Span extraction | 15 | Strict and relaxed span F1, per type, boundary vs type errors, 20 examples. |
| Brief and QA | 15 | ROUGE-L on 50+ references, faithfulness rate, abstain precision/recall, 10 failures read by a human. |
| Guarded generation | 5 | The guard catches planted bad numbers; dropped sentences are logged. |
| Engineering | 10 | Tests, CLI, API, seeds, no hard-coded paths, one command reproduces everything. |
| Report and error analysis | 5 | Claims match the tables, limitations are real, next steps are specific. |

Bands: **90–100** excellent, **75–89** solid, **60–74** pass, **under 60** rework the weak milestone.

## What you hand in

```
complaints-capstone/
  DATA.md              provenance, counts, split, PII, limits
  REPORT.md            the numbers table, 10+ errors, limitations, next steps
  MODEL_CARD.md        intended use, not-use, data, metrics per slice, risks
  src/                 the pipeline
  tests/               at least one test per stage
  predictions/         routing.jsonl, spans.jsonl, brief.jsonl, qa.jsonl, draft.jsonl
  requirements.txt
  Makefile             make test, make demo, make evaluate
```

Each predictions file has one row per test item: the input id, the prediction, and
(for QA) the evidence offsets or `null` for abstain. A reviewer must be able to diff
your predictions against the gold file without running your code.

## Rules

- **A model without a baseline is not a result.**
- **One split, frozen.** Tune on validation only. If you touch the test set twice, say so.
- **Every number comes from one command**, printed by the code, not typed by hand.
- **No unsupported numbers** in any generated text. The guard is part of the product.
- **Cite the data**: source, snapshot date, and the field you used.
- **Seeds fixed**, versions pinned.
- **Report the failures.** A perfect table is a red flag.

## Stretch goals

Pick one, not five:

- Calibrate the router (temperature scaling, reliability diagram) and add a confidence threshold with an abstain option.
- Replace the rules with a CRF, then a transformer token classifier; compare on the same gold spans.
- Add retrieval over past complaints to ground the brief (the RAG idea).
- Take scanned complaints as input: OCR with layout, then the same pipeline (document understanding).
- Take a call transcript as input: speech-to-text, then the same pipeline.
- Translate a sample to another language, rerun, and measure the drop (machine translation lineage).
- Active learning: rank unlabeled complaints by uncertainty, label 100, show the gain.

## Where to start

1. Read the [reference solution](01-reference-solution.html) and run it.
2. Pull your snapshot and write `DATA.md`. Do not model before the data card exists.
3. Do M1 and M2 in one sitting: offsets and a baseline. Everything after that is comparison.
