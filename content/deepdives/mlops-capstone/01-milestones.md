# Milestones

Seven milestones, in order. Each one has a goal, the build, a done check and the traps that catch most people. The hours are a guide for one person working alone; skip nothing, but cut scope inside a milestone before you skip one.

```mermaid
flowchart LR
  M0["M0 frame<br/>3h"] --> M1["M1 data<br/>6h"]
  M1 --> M2["M2 model<br/>8h"]
  M2 --> M3["M3 eval<br/>6h"]
  M3 --> M4["M4 LLM<br/>8h"]
  M4 --> M5["M5 serve<br/>8h"]
  M5 --> M6["M6 operate<br/>8h"]
  M6 -.->|"next quarter"| M2
```

## M0 - Frame it

**Goal:** turn "build something for support" into a decision you can measure.

**Build** `docs/brief.md` with:

- **The user and the job.** The agent on the other side of the screen, and the moment your service helps them (a ticket arrives, a queue decision is made, a reply is drafted).
- **The decision.** For each ticket: which intent, which priority, route to an agent with a draft, or escalate to a human queue.
- **A metric tree.** Business (first response time, containment, CSAT) → product (auto-drafted share, escalation precision) → model (macro-F1, per-intent recall, calibration, abstain rate) → system (p95 latency, cost per 1,000 tickets, error rate). Pick one primary metric and two guardrails.
- **A cost matrix.** What a mistake costs. A P1 payment issue routed as a newsletter is not the same as the reverse. Put numbers on it and let it set your thresholds.
- **Failure modes.** Five, each with how you would detect it: label leakage, silent model rot, prompt injection in a ticket, a hallucinated refund policy, PII in logs, the LLM being down.
- **Capacity arithmetic.** 4,000 tickets a day is about 2.8 a minute on average and maybe 15 a minute at dinner peak. How many replicas? What does the LLM call cost? Show the multiplication, not a feeling.

**Done when:** a reviewer can read it and answer "what would you cut if you had half the time?" without asking you.

**Trap:** optimising accuracy. With roughly 1,000 rows per intent, accuracy and macro-F1 agree on the test set, but the production mix is skewed: newsletter questions are common, payment problems are rare and expensive. Report per-intent recall and a cost-weighted score too.

## M1 - Data foundation

**Goal:** data you can rebuild from scratch and trust enough to train on.

```mermaid
flowchart LR
  R["Hub CSV<br/>26,872 rows"] --> I["ingest<br/>checksum + Parquet"]
  I --> V["validate<br/>schema · labels · dupes"]
  V --> S["split<br/>train · val · test"]
  S --> H["locked hard test<br/>typos · short · unseen intents"]
  V -->|"bad"| X["fail the stage"]
  S --> D["DVC cache<br/>dvc.lock hashes"]
  H --> D
```

**Build:**

- `src/ingest.py`: download through `datasets`, keep the raw snapshot immutable, write Parquet, record a SHA-256.
- A **catalog pass**: rows, columns, dtypes, nulls, label counts, category counts, exact duplicates, normalized duplicates, instruction length.
- `src/validate.py`: schema and dtypes, intent set equals the expected 27, no empty instruction, length bounds, no unknown placeholders, no nulls. Exit non-zero with a readable message.
- **Splits with a lock.** Train/val/test stratified. Then a **hard test** that is never trained on:
  - *shifted*: the test rows with 8% character noise, with spaces removed, and cut to 20 characters;
  - *unseen intents*: a group split that holds out 5 intents entirely.
  Save each as a file with its hash in `splits.json`, committed to git.
- A **near-duplicate audit** across the random split. Cosine similarity on character n-grams is enough. Report the share of test rows that have a near-twin in train.
- DVC: `dvc init`, a `dvc.yaml` with `ingest → validate → split`, a local or S3 remote, `dvc.lock` committed.
- `docs/data-card.md`: source, license, counts, known biases, duplicates, intended use, "not for" list.

**Done when:** `dvc repro split` works on a clean clone; a deliberately corrupted row makes the gate fail; the hard-test hashes are in git; the data card has the real counts.

**Traps:**

- A random split with near-duplicates on both sides. Measure the overlap before you believe any score.
- Leakage from `response`: it was written for the same intent. Use it for tone only.
- Committing the CSV to git and calling that versioning.

## M2 - Model and experiments

**Goal:** a baseline, a better model, and the evidence for choosing between them.

**Build:**

- Baselines you would actually defend: majority class, a keyword rule set, TF-IDF word + logistic regression, character n-grams + logistic regression. Optional: sentence embeddings + logistic regression, and a zero-shot LLM.
- MLflow tracking: every run logs params, the data hash, the git SHA, metrics on **clean, shifted and unseen** sets, and artifacts (confusion matrix, per-intent table).
- A comparison table in the README with the best run per family.
- The model registry: register the winner, give it a version, a stage and a model card (intended use, metrics, limitations, slices that fail, input signature).

**Done when:** at least 8 tracked runs, a registered model, and one command that reproduces the winning run.

**Traps:**

- The first model scores 99.5% and you stop. That number is the start of the work, not the end. Go to M3.
- Logging only accuracy. Log the slices and the confidence, or you cannot debug a regression later.
- A registry entry with no card: next quarter nobody knows what it was for.

## M3 - Evaluate and test

**Goal:** the number that tells the truth, plus tests that keep it true.

```mermaid
flowchart TB
  S["locked test set"] --> A["clean random"]
  S --> B["shifted: typos · no space · short"]
  S --> C["unseen intents: 5 held out"]
  A --> G{"gate"}
  B --> G
  C --> R["report only<br/>closed set cannot pass"]
  G -- "pass" --> K["register the model"]
  G -- "fail" --> F["stop the build<br/>print the slice"]
```

**Build:**

- `src/evaluate.py` that prints one table: rows are checks, columns are the model and the baseline, cells are macro-F1 or accuracy. Include the clean, shifted and unseen rows, and a near-duplicate-filtered row.
- **Slices:** per intent, per instruction-length quartile, has-order-number yes/no, confidence band. The worst slice is part of the report.
- **Calibration:** reliability bins, expected calibration error, and the abstain threshold. Justify the threshold with the cost matrix from M0.
- **Behavioural tests** (`tests/test_behavior.py`):
  - *invariance*: upper-casing and extra whitespace do not change the intent;
  - *directional*: 8% typos may drop the score, but not below the gate;
  - *minimum functionality*: empty or very short input returns `abstain`, never a confident label.
- **Data tests:** the validator runs in CI on a fixture sample.
- **An API test:** `TestClient` on `/triage` with a valid, an invalid and an oversized payload.
- **The gate:** `make eval --gate` exits non-zero when a threshold fails. Suggested gates: clean ≥ 0.95, typos ≥ 0.90, no-space ≥ 0.90, short-input abstain ≥ 0.90, and no intent below 0.80 recall. Tune them to your model and write one line on why each number.

**Done when:** `make eval` prints the honest table, a deliberately broken test fails the build, and every gate has a one-line reason.

**Traps:**

- Gates that only look at the clean set.
- Gates so tight that a legitimate change fails. Gates are a ratchet, not a wish list.
- Testing the model instead of the service. Test both.

## M4 - The LLM path

**Goal:** a drafted reply that is grounded, evaluated, cheap and safe when the model is down.

**Build:**

- `prompts/draft.v1.md` in git, with a changelog and the eval that justified each version.
- A structured output contract: `{draft, citations, confidence, escalate, reason}` validated against a schema. A reply that does not parse is an escalation, not a crash.
- **RAG over 15-20 help-centre articles.** Write them yourself (they are fictional BiteBridge policy). Chunk, embed, retrieve top 3, put the ids in the prompt, and only allow citations from the retrieved set.
- **Injection defence:** the ticket is data, never instructions. Delimit it, strip instruction-like text, allowlist citations, and never let the model call a tool from ticket text.
- **An eval set of 100 tickets**, scored 1-5 for groundedness, helpfulness, tone and safety. Use a judge model that is not the generator, and label 20 by hand. Report agreement between judge and human (Cohen's kappa is enough).
- **A cache:** exact hash cache first, semantic cache only if you can measure its hit rate and its false-hit rate.
- **A gateway:** timeout, two retries, a circuit breaker, and a template fallback. Prove the fallback with a fake endpoint that returns 500.
- **Cost:** a formula, an assumption table (input tokens, output tokens, price per million), and cost per 1,000 tickets for template, v1 and v3.

**Done when:** the eval report compares template, v1 and v3, the cache hit rate is measured, and the fallback test passes.

**Traps:**

- Judging with the same model that generated. It prefers its own text.
- No human spot check: a judge number without an agreement number is a rumour.
- A prompt with no version and no eval: you cannot tell whether the last edit helped.

## M5 - Package and serve

**Goal:** one command runs the service, and you have measured what it costs under load.

**Build:**

- FastAPI with `/triage`, `/draft`, `/healthz`, `/readyz`, `/metrics`. Pydantic request and response models, a request id, structured errors, and a timeout on the LLM call.
- Load the model once at startup. Expose the model version in `/healthz`. Never load per request.
- A multi-stage `Dockerfile`: build wheels in the builder, copy into a slim runtime, non-root user, pinned base image. The model artifact is mounted or pulled from the registry, not baked into the image.
- `docker compose` with api, mlflow, prometheus and grafana.
- A load test (locust or k6), 10 users for one minute. Record p50, p95, p99, error rate and CPU. The same table for the classifier alone and the draft endpoint.
- A rollout plan: blue-green or canary 5% → 25% → 100%, with the metric you watch at each step and the exact rollback command.
- Optionally, a Kubernetes `Deployment` + `Service` + `HPA` with readiness probes, and a `kind` cluster.

**Done when:** `docker compose up` serves a request, the load-test table is in the README, the image size and cold start are recorded, and the rollback is one command.

**Traps:**

- Shipping the training code and the dataset in the image.
- No readiness check, so the container takes traffic before the model is loaded.
- A canary with no metric: it is just a slower deploy.

## M6 - Operate and present

**Goal:** prove that when the system breaks, you find out before a customer does.

```mermaid
flowchart LR
  A["API"] --> P["Prometheus<br/>metrics"]
  P --> G["Grafana<br/>dashboard"]
  P --> R["Alert rules"]
  R --> O["On-call<br/>runbook"]
  O --> B{"bad?"}
  B -- "yes" --> X["Rollback or<br/>retrain"]
  X --> C["Champion /<br/>challenger"]
  C --> A
```

**Build:**

- Metrics: request count and latency histogram, predicted intent counts, confidence histogram, abstain rate, drift scores (PSI on intent mix, KS on length, embedding centroid distance), LLM tokens, cost, cache hits, fallback count.
- A Grafana dashboard with four panels and a screenshot in the README.
- Alert rules with thresholds and a `for:` duration: p95 latency > 500 ms for 10 min; abstain rate > 20% for 1 h; PSI > 0.2; 5xx > 1%; LLM fallback > 10% for 15 min.
- A runbook with three real scenarios: model server down, drift spike, bad deploy. Each has symptoms → check → action → rollback.
- A retraining policy: what triggers it (drift, a performance drop, a calendar), who reviews the challenger, and how it is promoted.
- **A chaos test you actually run:** kill the model container; send 100 shifted tickets; deploy a deliberately broken image. The right alert must fire, and you follow your own runbook to fix it.
- A design doc: requirements, capacity, cost, failure modes, alternatives rejected.
- A 5-minute demo script.

**Done when:** an alert fired in the chaos test, the dashboard shows it, the runbook resolved it, and the design doc and demo are done.

**Traps:**

- Dashboards nobody reads. Every panel should answer a question someone would ask at 2 a.m.
- Alerts without a runbook. An alert that only says "something is wrong" is noise.
- Retraining with no champion-challenger comparison: you are just deploying hope.

## After the capstone

If you want more, do one stretch item properly rather than three badly: a Kubernetes deploy, a real A/B test with a guardrail metric, a feature store for the ticket metadata, or distilling the LLM draft path into a smaller model and comparing cost and quality.
