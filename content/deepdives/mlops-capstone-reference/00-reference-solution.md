# Reference solution: BiteBridge triage capstone

> One worked answer to the [capstone](../mlops-capstone/index.html), not the only answer.
> The measured numbers in this guide come from a real run on 21 December 2026 with scikit-learn 1.8.0, a fixed seed, and the public Bitext dataset. The LLM section gives code and gates, not claimed judge scores: a judge number without your own eval set is a rumour.

## What this solution is

A small but complete support-triage system: a character-level classifier that routes tickets, a grounded drafting path that can escalate, and the lifecycle around them (versioned data, tracked experiments, a registry, tests, a container, metrics, drift, alerts, a retraining policy).

It is sized for one person in about 45 hours. Scored against the rubric it lands in the low 90s: most of the points in every area, and none of the Kubernetes bonus.

## The stack, and why

| Layer | Choice | Why this one |
|---|---|---|
| Data | Parquet + DVC | cheap, reproducible, and the remote can be a folder |
| Tracking and registry | MLflow | one tool for runs, artifacts and model versions |
| Model | char n-grams + logistic regression | robust to messy text, trains in seconds on CPU |
| Serving | FastAPI + uvicorn | typed schemas, free OpenAPI docs |
| Packaging | Docker multi-stage + compose | the image stays small, the stack runs with one command |
| CI | GitHub Actions | runs on every push, has a service container for MLflow |
| Monitoring | Prometheus + Grafana | pull-based metrics, alert rules as code |
| LLM | any OpenAI-compatible endpoint | swap local vLLM, Ollama or a hosted model without code changes |

## The architecture

```mermaid
flowchart LR
  A["agent console<br/>or curl"] --> B["FastAPI :8000"]
  B --> C["/triage<br/>classifier"]
  B --> D["/draft<br/>RAG + prompt"]
  B --> E["/healthz /readyz<br/>/metrics"]
  C --> M["model.joblib<br/>char 2-4 grams + LR"]
  D --> R["policy retriever<br/>top 3 chunks"]
  R --> L["LLM endpoint<br/>OpenAI-compatible"]
  D --> L
  L -. "timeout or 5xx" .-> F["template fallback<br/>+ escalate"]
  M --> P["Prometheus"]
  E --> P
  P --> G["Grafana dashboard"]
  P --> H["alert rules<br/>p95 · abstain · PSI · 5xx"]
  H --> O["runbook"]
  O -. "retrain" .-> M
```

## The repository

```text
bitebridge-triage/
  data/            raw/ processed/ splits.json      # DVC-tracked, git-ignored
  src/             ingest.py validate.py split.py train.py evaluate.py
  service/         app.py schemas.py Dockerfile
  prompts/         draft.v1.md draft.v3.md
  policies/        delivery.md refunds.md payments.md ...   # fictional help centre
  tests/           test_data.py test_behavior.py test_api.py
  monitoring/      drift.py alert_rules.yml
  docs/            brief.md data-card.md model-card.md design.md runbook.md
  dvc.yaml  params.yaml  requirements.txt  Makefile  docker-compose.yml
  .github/workflows/ci.yml
```

## Run it

```bash
git clone <your-repo> && cd bitebridge-triage
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
make data      # dvc repro: ingest -> validate -> split (downloads the Hub CSV once)
make train     # mlflow ui --backend-store-uri ./mlruns   (second shell)
make eval      # prints the honest table, exits non-zero if a gate fails
make serve     # docker compose up --build -> localhost:8000/docs
make test      # pytest + the data validator on a fixture
```

## What you should see

Measured on the 20% test split, macro-F1 unless stated. Two model families, same split:

| Check | word 1-2 grams + LR | char 2-4 grams + LR |
|---|---:|---:|
| clean random split | 0.995 | **0.998** |
| 8% character noise (typos) | 0.687 | **0.977** |
| spaces removed | 0.061 | **0.996** |
| cut to 20 characters | 0.516 | 0.527 |
| grouped split by normalized text | 0.993 | 0.998 |
| 5 intents held out entirely (accuracy) | 0.000 | 0.000 |

Three more numbers that shaped the design:

- Mean maximum probability for the shipped model: **0.972** on clean text, **0.778** under typos. 19% of typo predictions fall below 0.6, and those are the ones routed to a human.
- **2,237** exact duplicate instructions (2,862 after normalizing case and punctuation).
- **15.8%** of random-split test rows have a near-twin in train at cosine ≥ 0.99; the median test row has a train neighbour at 0.915.

The interpretation is the real lesson: the clean score is nearly saturated for every model, so it cannot choose between them. The shifted number can. The unseen-intent row is 0 by construction - a closed-set classifier cannot name a class it never saw - which is why the service abstains and escalates instead of forcing a label.

## The four decisions that earn the points

1. **Build the hard test before choosing the model.** The word model wins the clean split by nothing and loses the typo split by 29 points. Without the shifted set you would ship the fragile one.
2. **Gate on shifted data, report the clean one.** A gate on the clean set is a rubber stamp.
3. **Abstain is a product feature.** Low confidence or very short input goes to a human queue with a reason, not to a confident wrong label. It costs a little agent time and saves the expensive mistakes in the cost matrix.
4. **The LLM is an enhancement, not the spine.** Triage, routing and the fallback template work with the model endpoint down. The draft path degrades, the service does not.

## Where the rubric points come from

| Area | Evidence in this repo | Points |
|---|---|---:|
| Framing | `docs/brief.md`: metric tree, cost matrix, five failure modes, capacity math | 9 |
| Data | `dvc.yaml`, `splits.json` hashes, data card, near-duplicate audit | 14 |
| Modeling | tracked runs with data hashes, a comparison table, a registry entry with signature and card | 13 |
| Evaluation | clean/shifted/unseen table, worst slice, calibration, behavioural tests, CI gate | 15 |
| Serving | typed API, multi-stage image, load-test table, canary plan, rollback | 14 |
| Monitoring | metrics, four-panel dashboard, five alerts, runbook after a chaos test, retraining policy | 14 |
| LLM path | versioned prompts, RAG with citations, judge + human agreement, cache hit rate, fallback | 8 |
| Communication | design doc, demo with a failure, limitations | 5 |
| **Total** | | **92** |

## What is not here

- No Kubernetes, no A/B test, no feature store: they are bonus items, and a half-done bonus is worth less than a finished core.
- No LLM fine-tuning: prompting plus retrieval is the honest first version, and the eval tells you if it is enough.
- No invented LLM scores. The draft path's gates are in [Monitoring and LLMOps](03-monitoring-and-llmops.html); run them on your own tickets.

The next three pages are the code and the reasoning by area: [Data and training](01-data-and-training.html), [Serving and CI/CD](02-serving-and-cicd.html), [Monitoring and LLMOps](03-monitoring-and-llmops.html).
