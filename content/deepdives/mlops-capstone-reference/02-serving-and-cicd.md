# Serving and CI/CD

## The API contract

Write the contract before the code. It is the thing the agent console and the tests agree on.

| Endpoint | Takes | Returns | Errors |
|---|---|---|---|
| `POST /triage` | `{ticket_id, text, channel}` | `{intent, priority, confidence, route_to}` | 422 bad payload, 503 model not loaded |
| `POST /draft` | `{ticket_id, text, channel}` | `{draft, citations[], confidence, escalate, reason}` | 422, 503, 200 with `escalate:true` when the LLM fails |
| `GET /healthz` | - | `{ok, model, version}` | - |
| `GET /readyz` | - | 200 only when the model is loaded | 503 during startup |
| `GET /metrics` | - | Prometheus text | - |

The important design choice: **a failed draft is not a 500**. It is a 200 with `escalate: true` and a reason. The agent still gets an answer.

## The service

```python
import os
from typing import Literal
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="BiteBridge triage", version="1.0")
MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.joblib")
model = joblib.load(MODEL_PATH)                   # once, at startup

P1 = {"payment_issue", "complaint", "contact_customer_service", "track_refund"}

class Ticket(BaseModel):
    ticket_id: str
    text: str = Field(min_length=1, max_length=2000)
    channel: Literal["chat", "email", "web"] = "chat"

class Triage(BaseModel):
    intent: str
    priority: Literal["P1", "P2", "P3"]
    confidence: float
    route_to: Literal["agent", "human_queue"]

@app.post("/triage", response_model=Triage)
def triage(t: Ticket) -> Triage:
    p = model.predict_proba([t.text])[0]
    i = int(p.argmax())
    intent, conf = str(model.classes_[i]), float(p[i])
    if conf < 0.40 or len(t.text) < 12:
        return Triage(intent="unknown", priority="P2", confidence=conf, route_to="human_queue")
    return Triage(intent=intent, priority="P1" if intent in P1 else "P2",
                  confidence=conf, route_to="agent")

@app.get("/healthz")
def healthz():
    return {"ok": True, "model": "char-2-4gram-lr", "version": "1"}
```

The draft path is the same idea with more failure points, and every one of them ends in an escalation. This is a sketch of the shape: `retrieve`, `llm`, `PROMPT`, `Draft` and `escalate` are your own helpers.

```python
@app.post("/draft", response_model=Draft)
def draft(t: Ticket) -> Draft:
    try:
        chunks = retrieve(t.text, k=3)
        raw = llm.complete(PROMPT, ticket=t.text, chunks=chunks, timeout=8)
        out = Draft.model_validate_json(raw)
        if out.escalate or not set(out.citations) <= {c.id for c in chunks}:
            return escalate(t, "missing or unknown citation")
        return out
    except (TimeoutError, LLMError, ValidationError) as e:
        return escalate(t, type(e).__name__)
```

Metrics come from `prometheus_client`, mounted on the same app:

```python
from prometheus_client import Counter, Histogram, make_asgi_app

REQ = Counter("triage_requests_total", "requests", ["endpoint", "route"])
LAT = Histogram("triage_latency_seconds", "latency", ["endpoint"])
app.mount("/metrics", make_asgi_app())
```

## Tests that earn the rubric

```python
def triage(text):
    return client.post("/triage", json={"ticket_id": "t", "text": text}).json()

def test_case_invariance():
    assert triage("Where is my order?")["intent"] == triage("WHERE IS MY ORDER?")["intent"]

def test_short_input_abstains():
    assert triage("refund")["intent"] == "unknown"

def test_typo_does_not_collapse():
    clean = triage("i can't pay for my order")["intent"]
    noisy = triage("i cn't pa for my ordr")["intent"]
    assert noisy == clean

def test_reject_empty():
    assert client.post("/triage", json={"ticket_id": "t", "text": ""}).status_code == 422

def test_draft_escalates_when_llm_is_down(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    r = client.post("/draft", json={"ticket_id": "t", "text": "where is my order"})
    assert r.status_code == 200 and r.json()["escalate"] is True

def test_dataset_contract():
    assert validate.errors(pd.read_parquet("data/processed/train.parquet"), INTENTS) == []
```

The third test is the one people skip. It is the only one that catches a model that is accurate on clean text and useless on real text.

## CI: three pipelines, one workflow

```mermaid
flowchart LR
  P["push or PR"] --> L["lint + unit tests"]
  L --> D["data validation<br/>fixture sample"]
  D --> T["train on sample<br/>3 minutes"]
  T --> E["eval gate<br/>clean · typo · nospace"]
  E -- "pass" --> B["build image<br/>tag = git sha"]
  E -- "fail" --> X["stop, print the failing slice"]
  B --> R["push to registry"]
  R --> C["canary deploy<br/>manual approval"]
```

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.11", cache: pip}
      - run: pip install -r requirements.txt
      - run: pytest -q
      - run: python -m src.validate --sample
  gate:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.11", cache: pip}
      - run: pip install -r requirements.txt
      - run: dvc pull --allow-missing
      - run: python -m src.train --sample
      - run: python -m src.evaluate --gate
```

Three rules: the gate runs on the **shifted** sets too, the workflow prints the failing slice instead of a generic red X, and the image tag is the git SHA so a rollback is a tag, not a rebuild.

## Container

```dockerfile
FROM python:3.11-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip wheel --no-cache-dir -r requirements.txt -w /wheels

FROM python:3.11-slim
WORKDIR /app
RUN useradd -m app
COPY requirements.txt .
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
 && rm -rf /wheels
COPY service/ ./service/
USER app
EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

The model is **not** in the image. Mount it (or pull it from the registry at startup) so a model change does not need a rebuild:

```bash
docker run -p 8000:8000 -v "$PWD/artifacts:/models:ro" -e MODEL_PATH=/models/model.joblib triage:sha
```

Compose runs the whole stack:

```yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    volumes: ["./artifacts:/models:ro"]
    environment: [MODEL_PATH=/models/model.joblib]
  mlflow:
    image: ghcr.io/mlflow/mlflow
    command: mlflow server --host 0.0.0.0 --port 5000
    ports: ["5000:5000"]
  prometheus:
    image: prom/prometheus
    volumes: ["./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro"]
    ports: ["9090:9090"]
  grafana:
    image: grafana/grafana
    ports: ["3000:3000"]
```

Pin the images by digest before you call it reproducible.

## Load test

```python
# locustfile.py - run: locust -f locustfile.py --headless -u 10 -t 1m
from locust import HttpUser, task

class Agent(HttpUser):
    @task(4)
    def triage(self):
        self.client.post("/triage", json={"ticket_id": "t", "text": "my order is late"})

    @task(1)
    def draft(self):
        self.client.post("/draft", json={"ticket_id": "t", "text": "where is my refund"})
```

Record this table in the README. The numbers are yours; these are the columns that matter:

| Endpoint | Users | p50 | p95 | p99 | errors | CPU |
|---|---:|---:|---:|---:|---:|---:|
| /triage | 10 |  |  |  |  |  |
| /draft (stub LLM) | 10 |  |  |  |  |  |
| /draft (real LLM) | 10 |  |  |  |  |  |

The comparison between the stub and the real LLM is the interesting one: it tells you whether your latency budget belongs to the service or to the model.

## Rollout

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Canary rollout in three steps: 5 percent, 25 percent, then 100 percent. Each step waits and checks latency, errors and abstain rate; a failed check rolls back to the previous version.">
<text class="h" x="16" y="22">Canary, not a big bang</text>
<rect class="bxa" x="20" y="45" width="120" height="44" rx="6"/>
<text x="80" y="72" text-anchor="middle">canary 5%</text>
<rect class="bxa" x="180" y="45" width="120" height="44" rx="6"/>
<text x="240" y="72" text-anchor="middle">canary 25%</text>
<rect class="bxo" x="340" y="45" width="120" height="44" rx="6"/>
<text x="400" y="72" text-anchor="middle">full 100%</text>
<path class="ln" d="M140,67 H176" marker-end="url(#c12sa)"/>
<path class="ln" d="M300,67 H336" marker-end="url(#c12sa)"/>
<defs><marker id="c12sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="80" y="112" text-anchor="middle">30 min</text>
<text class="s m" x="240" y="112" text-anchor="middle">2 hours</text>
<text class="s m" x="400" y="112" text-anchor="middle">keep watching</text>
<text class="s m" x="16" y="140">every step checks: p95 latency · 5xx rate · abstain rate</text>
<rect class="bxw" x="180" y="158" width="120" height="40" rx="6"/>
<text x="240" y="183" text-anchor="middle">rollback v1</text>
<path class="lw dash" d="M240,112 V154" marker-end="url(#c12sw)"/>
<defs><marker id="c12sw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="208">one command, rehearsed before you need it</text>
</svg>
<figcaption>A canary is a metric with a delay. Without the checks it is just a slower deploy.</figcaption>
</figure>

| Step | Traffic | Wait | Promote if | Otherwise |
|---|---:|---:|---|---|
| 1 | 5% | 30 min | p95 < 300 ms, 5xx < 1%, abstain < 20% | rollback |
| 2 | 25% | 2 h | same, plus no intent below 0.8 recall | rollback |
| 3 | 100% | - | watch for 24 h | rollback |

Rollback is a rehearsed command, not a hope: `git checkout <previous-sha> && make deploy`. With Kubernetes it is `kubectl rollout undo deploy/triage`.

## Optional: Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: triage}
spec:
  replicas: 2
  selector: {matchLabels: {app: triage}}
  template:
    metadata: {labels: {app: triage}}
    spec:
      containers:
        - name: api
          image: ghcr.io/you/triage:sha
          ports: [{containerPort: 8000}]
          readinessProbe: {httpGet: {path: /readyz, port: 8000}, initialDelaySeconds: 5}
          resources:
            requests: {cpu: 250m, memory: 512Mi}
            limits: {cpu: "1", memory: 1Gi}
```

Add a `Service`, a `HorizontalPodAutoscaler` on CPU, and a `ConfigMap` for the thresholds. `kind` runs it locally.

## Traps

- The model loads per request. It works in a demo and dies at ten users.
- No readiness probe, so the first requests hit a half-loaded app.
- The dataset and training code are inside the image: 2 GB instead of 400 MB.
- The canary has no metric, so a bad release sits at 5% forever, or goes to 100% because the clock said so.
- Rollback was never tried. The one time you need it, it is broken.
