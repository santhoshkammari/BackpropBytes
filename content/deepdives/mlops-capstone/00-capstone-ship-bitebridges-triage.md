# Capstone: ship BiteBridge's support triage

> **Part 12 capstone · about 45 hours · CPU only · no paid API needed.**
> **Dataset:** [Bitext customer support LLM chatbot training dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
> **Reference solution:** in its own folder, [open it only after you have your own numbers](../mlops-capstone-reference/index.html).

## The brief

BiteBridge is a food-delivery marketplace. Its support team handles about 4,000 tickets a day across app chat, email and the website. A ticket is a short message plus some metadata: channel, order number (sometimes), customer tier, timestamp.

Today a ticket lands in a shared inbox. An agent reads it, guesses the topic, picks a canned reply from a spreadsheet, and either resolves it or sends it to another queue. The pain is not that agents are slow. The pain is that the system around them is blind:

- **Misroutes.** A payment problem filed as a newsletter question waits two days.
- **Inconsistent replies.** Two agents answer the same refund question differently.
- **No early warning.** When a delivery partner goes down, the first person to notice is a customer, not the team.
- **No memory.** Nobody can say whether last quarter's changes made support better or worse.

You are the first ML engineer on the support team. You have one quarter, a CPU-only budget, and agents who will use what you build only if it is trustworthy. Your job is not "train a classifier". Your job is to ship a small ML system that a support team can rely on, and to prove it with numbers.

## What you build

One service with two jobs behind the same API:

1. **Triage** - given a ticket, return `intent` (one of 27), a `priority` (P1, P2, P3), a `confidence`, and either `route_to: "agent"` or `route_to: "human_queue"`.
2. **Draft** - for tickets that are routed to an agent, draft a reply grounded in the help-centre articles, with citations, or escalate instead of guessing.

Around that service you build the parts that make it real: versioned data, tracked experiments, a model registry, tests, a container, a deployment with a rollback, a dashboard, alerts, and a retraining trigger.

```mermaid
flowchart LR
  T["Ticket<br/>text + metadata"] --> C["Triage model<br/>27 intents"]
  C --> P["Priority rules<br/>cost matrix"]
  C --> G{"Confident<br/>enough?"}
  G -- "no" --> H["Human queue<br/>with reason"]
  G -- "yes" --> R["Retrieve policy<br/>articles"]
  R --> D["LLM draft<br/>JSON + citations"]
  T --> R
  P --> D
  D --> A["FastAPI<br/>/triage /draft"]
  H --> A
  A --> O["Logs · metrics · traces"]
  O --> M["Drift and quality<br/>monitor"]
  M -- "trigger" --> C
```

## The dataset

[Bitext customer support training dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0, English, CSV on the Hub).

| Field | What it holds |
|---|---|
| `flags` | generation tags for the synthetic variants |
| `instruction` | the customer's message - **this is your input** |
| `category` | 11 high-level groups in the data (the card says 10 - check it) |
| `intent` | 27 labels, about 1,000 rows each - **this is your target** |
| `response` | an example assistant reply, full of `{{placeholders}}` |

It has 26,872 rows, 27 intents, and roughly 3.57 million tokens. It is a hybrid synthetic dataset: natural seeds expanded by NLG. That matters more than the row count.

```mermaid
flowchart TB
  subgraph E["easy to measure"]
    A["clean random split<br/>99%+ F1"]
  end
  subgraph H["hard to measure, closer to the job"]
    B["typos and messy text"]
    C["very short tickets"]
    D["a new intent nobody trained on"]
  end
  A --> L["the number that lies"]
  B --> T["the number that tells the truth"]
  C --> T
  D --> T
```

The clean score is not the point. The dataset is templated, near-duplicates are everywhere, and a bag-of-words model gets 99.5% macro-F1 on a random split. If you stop there you have learned nothing about MLOps. Your evaluation has to be harder than your training. Milestone M3 is where you build that.

Use the `response` column as a reference for tone, never as a label. It contains placeholders and is not grounded in any policy you serve.

## Milestones at a glance

| # | Milestone | Hours | Done when |
|---|---|---:|---|
| M0 | Frame it: user, metric, cost, failure modes | 3 | A one-page brief with a metric tree and a cost estimate |
| M1 | Data foundation: ingest, validate, split, version | 6 | `dvc repro split` from clean; a corrupted row fails the gate |
| M2 | Model and experiments: baselines, tracking, registry | 8 | At least 8 tracked runs and one registered model with a card |
| M3 | Evaluate and test: the hard test set, slices, CI gate | 6 | `make eval` prints the honest table; CI blocks a regression |
| M4 | The LLM path: prompt, RAG, judge, cache, fallback | 8 | An eval report comparing template, v1 and v3 prompts |
| M5 | Package and serve: API, Docker, load test, rollout | 8 | `docker compose up` serves; p95 measured; one-command rollback |
| M6 | Operate and present: metrics, drift, alerts, runbook | 8 | A chaos test fires the right alert; design doc and demo done |

The full definitions, with traps and done checks, are on [Milestones](01-milestones.html).

## Rubric at a glance

| Area | Points |
|---|---:|
| Problem framing and design | 10 |
| Data foundation and reproducibility | 15 |
| Modeling and experiment tracking | 15 |
| Evaluation and testing | 15 |
| Serving and deployment | 15 |
| Monitoring and operations | 15 |
| The LLM path and its evaluation | 10 |
| Communication and demo | 5 |
| **Total** | **100** |
| Stretch (bonus) | +10 |

Full levels and what earns each point: [Rubric and submission](02-rubric-and-submission.html).

## Constraints

- **CPU only.** The whole pipeline must finish in 30 minutes on a 4-core laptop. A GPU is a stretch, never a requirement.
- **No paid API.** The LLM path runs against a local model (Ollama, vLLM, llama.cpp) or a free tier you already have. The design must degrade to a template when the model is down.
- **Public data only.** The dataset is public. Never add real customer data, tokens or private logs.
- **No leakage.** The locked test set is touched once. No test rows in training, no labels derived from `response`, no near-duplicate crossing a split without being reported.
- **Pin everything.** `requirements.txt` with pinned versions, a fixed seed, a data hash.
- **Not notebooks only.** The final artifact is a repo: modules, a CLI or Makefile, tests and config. Notebooks are for exploration.
- **One page per decision.** Every design choice you would defend in a review gets a short note in `docs/decisions/`.

## Non-goals

Do not fine-tune an LLM, build a production-grade UI, or handle real-time streaming at scale. The point is the lifecycle, not another chatbot. A one-page HTML demo that shows the API responses is enough.

## Optional starter skeleton

You can start from an empty folder. If you want a shape to fill in, use this one:

```text
bitebridge-triage/
  data/            raw/ interim/ processed/      # DVC-tracked, git-ignored
  src/             ingest.py validate.py train.py evaluate.py
  service/         app.py schemas.py Dockerfile
  prompts/         draft.v1.md
  tests/           test_data.py test_behavior.py test_api.py
  monitoring/      drift.py alerts.yml
  docs/            brief.md model-card.md data-card.md design.md
  dvc.yaml  params.yaml  requirements.txt  Makefile
```

and a Makefile with the five commands the reviewers will run:

```make
data:    ; dvc repro split
train:   ; dvc repro train
eval:    ; python -m src.evaluate --gate
serve:   ; docker compose up --build
test:    ; pytest -q && python -m src.validate
```

## Read this first

The part 12 long reads are the theory behind the project. Skim the one you need, then come back to the build:

- [Data Infrastructure](../notes/data-infrastructure.html) - lakes, pipelines, feature stores, validation
- [Model Development](../notes/model-development.html) - tracking, registry, evaluation, model cards
- [MLOps](../notes/mlops.html) - CI/CD, continuous training, maturity, governance, cost
- [Deployment & Serving](../notes/deployment-serving.html) - serialization, batch vs online, frameworks, rollout
- [Monitoring & Observability](../notes/monitoring-observability.html) - drift, alerts, shadow mode, retraining
- [AI Engineering with Foundation Models](../notes/ai-engineering-with-foundation-models.html) - prompts, evals, caching, gateways
- [ML System Design](../notes/ml-system-design.html) - the design document you write in M0 and M6

## How to submit

Push the repo (public or a zip), and include this in the README:

1. The measured table from `make eval` (clean, shifted and unseen-intent numbers).
2. The load-test table (p50, p95, p99, errors).
3. A dashboard screenshot and the three alert rules.
4. A 5-minute demo (recorded or live).
5. The model card, data card and design doc.
6. A short "what I would do next" section - honest limitations beat a polished story.

The rubric rewards evidence, not claims. If a number is not in your repo, it did not happen.
