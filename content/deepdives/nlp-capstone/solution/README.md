# Reference solution: complaint triage and grounded briefing

This is the worked solution for the part 08 capstone
(`../00-capstone-project.md` on the site). It is a small, complete NLP service:
clean text with offsets, route complaints, extract facts, write a grounded brief,
answer questions with evidence, draft a reply, and score all of it honestly.

It is deliberately a *reference*, not a product: the models are small and the
point is the shape of the pipeline, the evaluation and the failure analysis.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make test     # 30 unit tests
make demo     # every stage on data/sample.jsonl
make triage   # one text through extraction, brief and QA
```

Only `numpy` is needed to run the demo; `pytest` is needed for the tests.

## Layout

| Path | What it does |
| --- | --- |
| `complaints/text.py` | Tokens and sentences with character offsets; PII spans and redaction. |
| `complaints/data.py` | Load CSV/JSONL, near-duplicate removal, chronological train/test split. |
| `complaints/route.py` | From-scratch TF-IDF, multinomial NB, softmax regression, macro-F1 and confusion pairs. |
| `complaints/extract.py` | Rule-based span extraction, BIO conversion, strict and relaxed span scoring. |
| `complaints/brief.py` | Extractive brief, span QA with abstain, guarded reply draft, ROUGE-L. |
| `complaints/evaluate.py` | Bootstrap confidence intervals, paired bootstrap, exact McNemar. |
| `complaints/cli.py` | `demo` and `triage` commands. |
| `tests/` | One file per module. |
| `data/sample.jsonl` | **Synthetic** complaints (written for this guide), 40 rows, 4 products. |

## About the data

`data/sample.jsonl` is synthetic. It exists so the code and the tests run
without a download; its numbers say nothing about model quality. The real
project uses the CFPB Consumer Complaint Database:
<https://www.consumerfinance.gov/data-research/consumer-complaints/>.
The live database no longer publishes consumer narratives (removed in
September 2026), so use a dated snapshot or the FOIA narratives archive; see
the capstone page for links.

## What is simplified on purpose

| Here | At full scale |
| --- | --- |
| Dense TF-IDF, `max_features=2000` | `sklearn` sparse TF-IDF (word 1-2 grams, `min_df=2`, sublinear tf) |
| Naive Bayes / softmax in numpy | Linear SVM or logistic regression, then a fine-tuned encoder (MiniLM, DistilBERT, ModernBERT) |
| Regex and gazetteers for spans | CRF or transformer token classification on BIO labels, with the rules kept as features |
| `[.!?]` sentence splitter | PySBD or spaCy's sentence segmenter |
| Template reply | Small open LLM, still behind the number/date guard |
| ROUGE-L only | ROUGE-L plus BERTScore and a faithfulness check on every sentence |
