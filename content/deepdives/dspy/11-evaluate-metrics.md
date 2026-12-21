# 11. Evaluation and metrics: scoring a program

> Scope: `dspy/evaluate/` (`evaluate.py`, `metrics.py`, `auto_evaluation.py`) and `dspy/utils/parallelizer.py` as the executor it uses. Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    DS["devset: list of Example"] --> EX["ParallelExecutor (section 13)"]
    PROG["program"] --> EX
    MET["metric(example, prediction[, trace])"] --> EX
    EX --> ROW["(example, prediction, score) per row"]
    ROW --> AGG["sum scores / count -> percentage"]
    AGG --> ER["EvaluationResult(score, results)"]
    ER --> TABLE["optional pandas table"]
    ER --> CSV["optional CSV / JSON file"]
    ER --> OPT["optimizers read .score"]
```

`Evaluate` is the shared scoring harness. Every optimizer in sections 07 to 10 calls it to compare candidates.

## What this part does

- **`Evaluate`** runs a program over a dataset in parallel, applies a metric to each result, collects failures, and returns one aggregate score plus per-example rows.
- **`metrics.py`** provides classic text metrics: exact match, token F1, HotPotQA F1, precision, passage match, and metric functions in DSPy's `(example, pred, trace)` shape.
- **`auto_evaluation.py`** provides LLM-as-judge metrics: semantic F1, answer completeness, groundedness, and their combination.

Input: a program, a devset, a metric. Output: `EvaluationResult(score, results)`.

## File map

| Path | What it holds |
| - | - |
| `evaluate/evaluate.py` | `Evaluate`, `EvaluationResult`, table and export helpers. |
| `evaluate/metrics.py` | `EM`, `F1`, `HotPotF1`, `normalize_text`, `em_score`, `f1_score`, `hotpot_f1_score`, `precision_score`, `answer_exact_match`, `answer_passage_match`. |
| `evaluate/auto_evaluation.py` | `SemanticF1`, `CompleteAndGrounded`, and their judge signatures. |
| `utils/parallelizer.py` | `ParallelExecutor`: thread pool, progress bar, error budget, straggler resubmission. |

## How it works, step by step

### 1. The metric contract

A metric is any callable:

```python
def metric(example, pred, trace=None) -> bool | float | Prediction:
    ...
```

- `example` is the gold `Example`.
- `pred` is the program's `Prediction`.
- `trace` is the list of `(predictor, inputs, output)` entries, passed by optimizers that need to see the steps. Plain evaluation calls it without a trace.
- The return value is a bool (correct or not), a number (partial credit), or a `Prediction` with a `score` field (GEPA feedback).

### 2. Evaluate

`Evaluate(devset, metric, num_threads, display_progress, display_table, max_errors, provide_traceback, failure_score=0.0, timeout=120, straggler_limit=3)`.

`__call__(program, metric=None, devset=None, ...)`:

1. Resolves each argument against the constructor defaults.
2. Raises on an empty devset.
3. Builds a `ParallelExecutor` with threads, error budget (`settings.max_errors` if unset), traceback flag, `compare_results=True`, timeout and straggler limit.
4. Defines `process_item(example)` as `prediction = program(**example.inputs()); score = metric(example, prediction)`.
5. Runs it over the devset. Only the marked input fields are passed, because `Module.batch` and `Evaluate` use `example.inputs()`.
6. Replaces failed rows (`None`) with `(Prediction(), failure_score)`.
7. Computes `ncorrect = sum(scores)`, and `score = round(100 * ncorrect / len(devset), 2)`. The score is a percentage, so a metric returning 0.5 per example gives 50 for a perfect half.
8. Optionally builds a pandas table (truncated cells), displays it, and writes CSV or JSON.

`EvaluationResult` subclasses `Prediction`, so it carries `score` and `results` as fields and can be compared like any prediction.

### 3. ParallelExecutor semantics

Parallelism is real threads with a progress bar. Important behaviors:

- A worker exception is caught and recorded, not raised immediately, until the error budget (`max_errors`) is exceeded.
- A straggler is an example still running when fewer than `straggler_limit` tasks remain and it has exceeded `timeout` seconds. It is resubmitted once, so a hung network call does not block the whole run. `timeout=0` disables this.
- Results keep input order.
- Settings overrides (contextvars) are copied into every worker thread.

### 4. Classic metrics

All string metrics normalize first (`normalize_text`): Unicode NFD, lowercase, remove punctuation, remove English articles, collapse whitespace.

| Function | Meaning |
| - | - |
| `em_score(pred, gold)` | Normalized equality, bool. |
| `f1_score(pred, gold)` | Token overlap F1. |
| `hotpot_f1_score(pred, gold)` | F1 but yes/no/noanswer mismatches score 0. |
| `precision_score(pred, gold)` | Token precision. |
| `EM(pred, answers)` | Max exact match over a list of references. |
| `F1(pred, answers)` | Max F1 over references. |
| `HotPotF1(pred, answers)` | Max HotPot F1 over references. |
| `answer_exact_match(example, pred, trace=None, frac=1.0)` | DSPy metric: exact match, or F1 at least `frac`. |
| `answer_passage_match(example, pred, trace=None)` | True if any passage in `pred.context` contains an answer. |

### 5. LLM-as-judge metrics

`auto_evaluation.py` defines judge signatures and modules:

- **`SemanticF1(threshold=0.66, decompositional=False)`**: a `ChainOfThought` judges recall and precision of `pred.response` against `example.response`, then computes F1. With `decompositional=True`, the judge first lists key ideas.
- **`AnswerCompleteness`**: how much of the ground truth the response covers.
- **`AnswerGroundedness`**: how much of the response is supported by `pred.context`.
- **`CompleteAndGrounded(threshold=0.66)`**: F1 of completeness and groundedness.

These return `Prediction(score=...)` when `trace is None`, and a bool threshold comparison during optimization.

```mermaid
flowchart LR
    E["example"] --> M{"metric type"}
    P["prediction"] --> M
    M --> STR["string metric: EM, F1"]
    M --> JUDGE["LLM judge: SemanticF1, CompleteAndGrounded"]
    M --> CUSTOM["user metric: bool or float"]
    STR --> SC["score"]
    JUDGE --> SC
    CUSTOM --> SC
    SC --> AVG["average over devset"]
    AVG --> PCT["percentage score"]
```

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `Evaluate` | `evaluate.py` | `devset`, `metric`, `num_threads`, `display_progress`, `display_table`, `max_errors`, `provide_traceback`, `failure_score`, `timeout`, `straggler_limit`, `save_as_csv`, `save_as_json`. |
| `EvaluationResult` | `evaluate.py` | `score` (percentage), `results` (list of `(example, prediction, score)`). |
| `ParallelExecutor` | `parallelizer.py` | `num_threads`, `max_errors`, `disable_progress_bar`, `provide_traceback`, `compare_results`, `timeout`, `straggler_limit`. |

## Pseudocode

```python
# simplified from Evaluate.__call__
def __call__(self, program, metric=None, devset=None, ...):
    metric = metric or self.metric
    devset = devset or self.devset
    executor = ParallelExecutor(num_threads=...,
                                max_errors=self.max_errors or dspy.settings.max_errors,
                                display_progress=...)

    def process_item(example):
        prediction = program(**example.inputs())
        return prediction, metric(example, prediction)

    rows = executor.execute(process_item, devset)
    rows = [((dspy.Prediction(), self.failure_score) if r is None else r) for r in rows]
    results = [(ex, pred, score) for ex, (pred, score) in zip(devset, rows, strict=False)]
    total = sum(score for *_, score in results)
    return EvaluationResult(score=round(100 * total / len(devset), 2), results=results)
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `num_threads` | `Evaluate` / settings | Parallel workers. |
| `display_progress`, `display_table` | `Evaluate` | Progress bar, result table (a number truncates rows). |
| `max_errors` | `Evaluate` / settings | Error budget before the run raises. |
| `provide_traceback` | `Evaluate` | Include tracebacks in error logs. |
| `failure_score` | `Evaluate` | Score for a failed example. |
| `timeout`, `straggler_limit` | `Evaluate` | Straggler resubmission. |
| `save_as_csv`, `save_as_json` | `Evaluate` | Write the result rows to a file. |
| `frac` | `answer_exact_match` | 1.0 for exact match, lower for F1 threshold. |
| `threshold` | `SemanticF1`, `CompleteAndGrounded` | Pass mark during optimization. |

## How it connects

- **From modules** (section 02): calls `program(**example.inputs())` and reads `Example.inputs()`.
- **From the parallelizer** (section 13): all concurrency, error accounting and straggler handling live there.
- **To optimizers** (sections 07 to 10): every candidate program is scored through `Evaluate`; `.score` drives selection.
- **To GEPA** (section 09): `Evaluate` is used with `return_all_scores=True`, and metric feedback becomes the reflective dataset.
- **To callbacks** (section 06): `Evaluate.__call__` is wrapped with `with_callbacks`, firing `on_evaluate_start/end`.

## Not confirmed

- None.
