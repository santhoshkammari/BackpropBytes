# 09. GEPA: reflective evolutionary prompt search

> Scope: `dspy/teleprompt/gepa/` (`gepa.py`, `gepa_utils.py`, `instruction_proposal.py`, `gepa_flex_utils.py`) and the external `gepa` package it calls. Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    SEED["seed candidate: instructions per predictor + Flex module source"] --> POOL["candidate pool"]
    POOL --> SEL["select candidate (pareto or current_best)"]
    SEL --> RUN["run on reflection minibatch"]
    RUN --> TRACE["captured traces"]
    TRACE --> FEED["metric returns score + feedback"]
    FEED --> REF["reflection LM proposes new instruction or code"]
    REF --> CHILD["child candidate"]
    CHILD --> EVAL["evaluate on minibatch"]
    EVAL --> PARETO["update per-instance Pareto frontier"]
    PARETO --> POOL
    PARETO --> MERGE["merge two successful parents (optional)"]
    MERGE --> POOL
    POOL --> BEST["best_candidate -> build_program"]
```

GEPA treats a program as a set of *text components* and evolves them. Each candidate is a dict of component name to text: an instruction for each predictor, or source code for each `dspy.Flex` module. A candidate is scored, gets feedback from a metric or reflection LM, and the best parts are merged into new candidates.

## What this part does

GEPA (Genetic-Pareto) is an evolutionary optimizer from the paper *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*. The search engine lives in the external `gepa` package. DSPy supplies the glue:

- **`DspyAdapter`** implements the `GEPAAdapter` protocol: evaluate a candidate, build a reflective dataset, propose new text.
- **`GEPA`** (the Teleprompter) validates options, computes a budget, seeds the candidate, calls `gepa.optimize`, and rebuilds a DSPy program from the winning candidate.
- **`InstructionProposer`** is the default reflection prompt and parser.
- **`gepa_flex_utils`** adds code optimization for `dspy.Flex` modules.

Input: a student module, trainset, optional valset, a metric with 5 arguments, and a reflection LM. Output: a compiled module, optionally with `detailed_results` (`DspyGEPAResult`).

## File map

| Path | What it holds |
| - | - |
| `teleprompt/gepa/gepa.py` | `GEPA` teleprompter, `DspyGEPAResult`, `GEPAFeedbackMetric` protocol, `auto_budget`, `compile`. |
| `teleprompt/gepa/gepa_utils.py` | `DspyAdapter`, `PredictorFeedbackFn`, `ScoreWithFeedback`, `CodeProposalFn`, `format_history_for_reflection`, `LoggerAdapter`. |
| `teleprompt/gepa/instruction_proposal.py` | `InstructionProposer`, `ProposeInstruction`, `CompressInstruction`, skill loading, history compaction, multimodal proposers. |
| `teleprompt/gepa/gepa_flex_utils.py` | `enumerate_flex_submodules`, `flex_task_context`, `propose_code`, `rebind_flex_code`, `code_reflective_records`, `evaluate_with_trace`. |
| `gepa` package | The engine: `optimize`, `GEPAResult`, Pareto selection, merge, stopping conditions. |

## How it works, step by step

### 1. Setup and budget

`GEPA.__init__` validates:

- The metric must accept five positional arguments: `(gold, pred, trace, pred_name, pred_trace)`. It binds `None` five times and raises a helpful `TypeError` if that fails.
- Exactly one budget source: `auto`, `max_full_evals` or `max_metric_calls`.
- `reflection_lm` or a custom `instruction_proposer` must be given.
- `track_best_outputs` requires `track_stats`.
- `max_reflection_cost` is refused because DSPy LMs do not expose the cumulative cost interface GEPA needs.

`auto` presets are `light: n=6`, `medium: n=12`, `heavy: n=18`. `auto_budget` converts them to an approximate metric-call count: one full validation, five bootstrapping trials per candidate, N minibatch evaluations, and periodic full evaluations every 5 trials.

### 2. Components and the seed candidate

In `compile`:

```python
instruction_predictors = list(student.named_predictors())
flex_submodules = enumerate_flex_submodules(student)
seed = {name: pred.signature.instructions for name, pred in instruction_predictors}
seed.update({path: flex.module_src for path, flex in flex_submodules.items()})
```

A predictor inside a `Flex` is excluded from the instruction components, because the whole `Flex` is optimized as one code component under its parameter path.

### 3. The adapter contract

`DspyAdapter` implements the three methods the GEPA engine calls:

| Method | What it does |
| - | - |
| `evaluate(batch, candidate, capture_traces)` | Builds the program from the candidate, runs it on the batch, returns `EvaluationBatch(outputs, scores, trajectories)`. |
| `make_reflective_dataset(candidate, eval_batch, components_to_update)` | For each component, collects the trace entries that belong to it, with inputs and outputs, to show the reflection LM. |
| `propose_new_texts(candidate, reflective_dataset, components_to_update)` | Calls the instruction proposer (and the code proposer for `Flex` components) and returns new texts. |

`evaluate` details:

- `build_program` deep-copies the student, applies `candidate[name]` with `signature.with_instructions(...)`, and rebinds any `Flex` code.
- A candidate that fails to parse or bind is scored as all failures, not raised.
- With `capture_traces=True`, it uses `bootstrap_trace_data` (section 07) so each example carries its full trace.
- Without traces, it uses `Evaluate` with `return_all_scores=True`.
- Scores may be plain numbers or `ScoreWithFeedback(score=..., feedback=..., objective_scores=...)`. `_extract_score_and_objective_scores` splits them, and `failure_score` fills missing values.
- `batch_evaluate` splits `num_threads` across candidates and runs each candidate in its own copied context.

### 4. The evolutionary loop

The engine (`gepa.optimize`) owns the loop:

1. Pick a parent from the pool, either from the Pareto frontier (each validation instance keeps the candidates that are best on it) or the current best.
2. Run the parent on a minibatch of `reflection_minibatch_size` examples (default 3).
3. Ask the metric for a score and feedback per example and per predictor.
4. Select components to update (`round_robin` by default, or `all`, or a custom selector).
5. Ask the reflection LM to write a new instruction for each selected component, using the failing examples.
6. Evaluate the child. Update the Pareto frontier.
7. Optionally merge two successful parents: combine the best components of each and evaluate the result, up to `max_merge_invocations`.

Candidates keep `parents` links, per-instance scores, and the evaluation count at discovery, so the final result has a lineage.

### 5. Reflection and proposal

`InstructionProposer` builds the reflection prompt and parses the reply. It supports:

- `skills`: reference material (skill files, directories with `SKILL.md`, or inline text) rendered into the prompt.
- `additional_instructions` and `base_instructions`.
- `max_chars`: a length limit validated with pydantic after one compression attempt; an oversized answer raises rather than being truncated silently.
- `truncate_history_outputs`: shortens long tool results in history.
- `adapter`: the adapter for the proposer's own calls (default `JSONAdapter`).

The default proposal uses `dspy.Predict` with the `ProposeInstruction` signature. Failures are compressed with `CompressInstruction` if the first answer is too long.

### 6. Flex code optimization

`dspy.Flex` is a module whose implementation is optimizable code. For each Flex, GEPA treats `module_src` (the full source of a `dspy.Module` subclass) as a component. `propose_code` asks the reflection LM to rewrite that source from failing examples. `rebind_flex_code` compiles the new source and swaps it into the program. A syntax error scores the candidate as a failure; a runtime error appears per example when the code runs.

### 7. Results

`compile` returns `adapter.build_program(gepa_result.best_candidate)`. With `track_stats=True`, it also attaches `detailed_results` as a `DspyGEPAResult`:

| Field | Meaning |
| - | - |
| `candidates` | Every proposed program. |
| `parents` | Lineage per candidate. |
| `val_aggregate_scores` | Aggregate validation score per candidate. |
| `val_subscores` | Per-instance score per candidate. |
| `per_val_instance_best_candidates` | Pareto sets per instance. |
| `discovery_eval_counts` | Metric calls spent when each candidate was found. |
| `total_metric_calls`, `num_full_val_evals` | Budget actually used. |
| `best_idx`, `best_candidate` | Winner. |
| `best_outputs_valset` | Best prediction per task, when `track_best_outputs` is on. |

```mermaid
sequenceDiagram
    participant G as gepa.optimize
    participant A as DspyAdapter
    participant P as DSPy program
    participant M as metric
    participant R as reflection LM
    G->>A: evaluate(batch, candidate, capture_traces=True)
    A->>P: build_program(candidate)
    A->>P: run batch with traces
    P-->>A: predictions + traces
    A->>M: metric(gold, pred, trace, pred_name, pred_trace)
    M-->>A: score + feedback
    A-->>G: EvaluationBatch
    G->>A: make_reflective_dataset(...)
    A-->>G: per-component examples
    G->>A: propose_new_texts(...)
    A->>R: reflection prompt
    R-->>A: new instruction or code
    A-->>G: updated candidate
    G->>G: update Pareto frontier, maybe merge
```

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `GEPA` | `gepa.py` | `metric_fn`, `auto`, `max_metric_calls`, `reflection_lm`, `reflection_minibatch_size`, `candidate_selection_strategy`, `use_merge`, `num_threads`, `failure_score`, `perfect_score`, `log_dir`, `track_stats`, `seed`, `gepa_kwargs`. |
| `DspyGEPAResult` | `gepa.py` | Frozen dataclass with candidates, parents, scores, Pareto sets, discovery counts, budget, best index. |
| `DspyAdapter` | `gepa_utils.py` | `student`, `metric_fn`, `feedback_map`, `failure_score`, `num_threads`, `rng`, `reflection_lm`, proposers, `_flex_paths`, task descriptions. |
| `ScoreWithFeedback` | `gepa_utils.py` | TypedDict: `score`, `feedback`, optional `objective_scores`. |
| `InstructionProposer` | `instruction_proposal.py` | Skill list, instructions, `max_chars`, adapter, truncation flags. |

## Pseudocode

```python
# simplified from GEPA.compile and the gepa engine loop
def compile(self, student, *, trainset, valset=None):
    self.max_metric_calls = self.budget(trainset, valset)
    instruction_predictors = list(student.named_predictors())
    flex = enumerate_flex_submodules(student)
    seed = {name: pred.signature.instructions for name, pred in instruction_predictors}
    seed.update({path: f.module_src for path, f in flex.items()})

    adapter = DspyAdapter(student, self.metric_fn, feedback_map, reflection_lm=self.reflection_lm)
    result = gepa.optimize(seed_candidate=seed, trainset=trainset, valset=valset or trainset,
                           adapter=adapter, max_metric_calls=self.max_metric_calls, ...)

    best = adapter.build_program(result.best_candidate)
    if self.track_stats:
        best.detailed_results = DspyGEPAResult.from_gepa_result(result, adapter)
    return best

# inside the engine (one iteration)
parent = select_from_pareto(pool) if strategy == "pareto" else best_candidate(pool)
batch = sample_minibatch(trainset, size=reflection_minibatch_size)
eval = adapter.evaluate(batch, parent, capture_traces=True)
dataset = adapter.make_reflective_dataset(parent, eval, select_components())
child = {**parent, **adapter.propose_new_texts(parent, dataset, select_components())}
child_eval = adapter.evaluate(batch, child)
pareto.update(child, child_eval)
if use_merge and merge_budget_left:
    merged = merge(best_parts_of_two_parents())
    pareto.update(merged, adapter.evaluate(batch, merged))
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `auto`, `max_full_evals`, `max_metric_calls` | `GEPA` | Exactly one budget setting. |
| `reflection_lm` | `GEPA` | LM used to propose new text (a strong model is recommended). |
| `reflection_minibatch_size` | `GEPA` | Examples per reflection step (default 3). |
| `candidate_selection_strategy` | `GEPA` | `"pareto"` (default) or `"current_best"`. |
| `component_selector` | `GEPA` | `"round_robin"`, `"all"`, or a custom selector. |
| `skip_perfect_score` | `GEPA` | Skip examples that already score perfectly. |
| `use_merge`, `max_merge_invocations` | `GEPA` | Enable merging and cap its attempts. |
| `failure_score`, `perfect_score` | `GEPA` | Metric range hints. |
| `num_threads` | `GEPA` | Total evaluation concurrency. |
| `log_dir` | `GEPA` | Checkpoint and log directory; rerunning resumes. |
| `track_stats`, `track_best_outputs` | `GEPA` | Attach `DspyGEPAResult` and per-task best outputs. |
| `use_wandb`, `use_mlflow` | `GEPA` | Experiment tracking. |
| `seed` | `GEPA` | Reproducibility. |
| `instruction_proposer` | `GEPA` | Replace the default `InstructionProposer`. |
| `code_proposer` | `GEPA` | Replace the `Flex` code proposer. |
| `gepa_kwargs` | `GEPA` | Pass-through to `gepa.optimize` (batch sampler, stop callbacks, eval policy, ...). |

## How it connects

- **From sections 07 and 08**: GEPA is the search-based successor of the instruction optimizers; it uses `bootstrap_trace_data` and `Evaluate`.
- **To modules** (section 02): candidates are rebuilt with `student.deepcopy()` and `named_predictors()`.
- **To signatures** (section 01): each new instruction is applied with `with_instructions`.
- **To LM clients** (section 05): reflection calls go through a normal `dspy.LM`.
- **To settings** (section 06): `num_threads` and callbacks come from settings; `dspy.context(lm=reflection_lm)` scopes the proposer.
- **To finetuning** (section 10): `BetterTogether` can sequence GEPA with `BootstrapFinetune`.

## Not confirmed

- None.
