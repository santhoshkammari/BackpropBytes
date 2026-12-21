# 07. Teleprompters: the optimizer base and demo-based optimizers

> Scope: `dspy/teleprompt/` (`teleprompt.py`, `vanilla.py`, `bootstrap.py`, `bootstrap_trace.py`, `ensemble.py`, `knn_fewshot.py`, `infer_rules.py`, `random_search.py`, `teleprompt_optuna.py`). Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    T["Teleprompter (base)"] --> L["LabeledFewShot: put k labeled demos in each predictor"]
    T --> B["BootstrapFewShot: run teacher, keep successful traces as demos"]
    B --> R["BootstrapFewShotWithRandomSearch: try many seeds and pick the best"]
    B --> O["BootstrapFewShotWithOptuna: Optuna searches the demo counts"]
    B --> K["KNNFewShot: choose demos per input by KNN"]
    B --> I["InferRules: induce rules, then evaluate candidates"]
    T --> E["Ensemble: run several programs and reduce the outputs"]
    B --> BT["bootstrap_trace_data: traces plus scores for training"]
    B --> C["student._compiled = True"]
```

A *teleprompter* (DSPy's old name for an optimizer) takes a program and a training set and returns an improved program. The simplest ones only edit the `demos` list of each predictor. The instruction optimizers in sections 08 and 09 also rewrite signatures.

## What this part does

Every optimizer shares one shape:

```python
optimizer = SomeOptimizer(metric=..., ...)
compiled = optimizer.compile(student, trainset=..., teacher=...)
```

- **Input:** an uncompiled `student` module, a `trainset` of `Example`s with inputs marked, optionally a `teacher`, a validation set, and a metric `(example, prediction, trace) -> score`.
- **Output:** a new or modified module with `_compiled = True`.

This section covers the demo-based family, which is the foundation of most others:

| Optimizer | Idea |
| - | - |
| `LabeledFewShot` | Put the first (or random) k labeled examples into every predictor. |
| `BootstrapFewShot` | Run the teacher on training examples, keep only traces that pass the metric, use them as demos. |
| `BootstrapFewShotWithRandomSearch` | Run bootstrap with many seeds and demo counts, evaluate each, keep the best. |
| `BootstrapFewShotWithOptuna` | Let Optuna choose the demo counts instead of a grid/random loop. |
| `KNNFewShot` | At call time, pick the k nearest training examples as demos for this input. |
| `InferRules` | Induce natural-language rules with an LM and keep the best-scoring candidate. |
| `Ensemble` | Wrap several programs, run all of them, reduce the outputs. |

## File map

| Path | What it holds |
| - | - |
| `teleprompt/teleprompt.py` | `Teleprompter` base class and compile-callback wrapping. |
| `teleprompt/vanilla.py` | `LabeledFewShot`. |
| `teleprompt/bootstrap.py` | `BootstrapFewShot`: `_prepare_student_and_teacher`, `_prepare_predictor_mappings`, `_bootstrap`, `_bootstrap_one_example`, `_train`. |
| `teleprompt/bootstrap_trace.py` | `bootstrap_trace_data`, `TraceData`, `FailedPrediction`. |
| `teleprompt/random_search.py` | `BootstrapFewShotWithRandomSearch`. |
| `teleprompt/teleprompt_optuna.py` | `BootstrapFewShotWithOptuna`. |
| `teleprompt/knn_fewshot.py` | `KNNFewShot`. |
| `teleprompt/infer_rules.py` | `InferRules`, `RulesInductionProgram`. |
| `teleprompt/ensemble.py` | `Ensemble`. |

## How it works, step by step

### 1. The base class

`Teleprompter.compile(student, *, trainset, teacher=None, valset=None, **kwargs)` raises `NotImplementedError`. `__init_subclass__` wraps each subclass's `compile` with callbacks (`on_compile_start` / `on_compile_end`). A contextvar (`_ACTIVE_COMPILES`) prevents nested compiles of the same instance from firing duplicate events.

### 2. LabeledFewShot

`LabeledFewShot(k=16).compile(student, trainset, sample=True)`:

1. `student.reset_copy()`: a deep copy with every predictor reset.
2. For each predictor, set `demos` to k sampled (or first k) training examples.

No LM calls. It is the baseline used as a teacher warm-up inside other optimizers.

### 3. BootstrapFewShot

This is the central demo optimizer. Its state:

- `metric`, `metric_threshold`
- `max_bootstrapped_demos` (4)
- `max_labeled_demos` (16)
- `max_rounds` (1)
- `max_errors`
- `teacher_settings`

`compile(student, teacher=None, trainset=...)`:

1. **`_prepare_student_and_teacher`**: `student = student.reset_copy()`, `teacher = teacher.deepcopy()` or `student.deepcopy()`. The student must be uncompiled. The teacher gets `LabeledFewShot(max_labeled_demos)` demos first.
2. **`_prepare_predictor_mappings`**: pairs student and teacher predictors by name, checks they have the same structure and equal signatures, and builds `name2predictor` and `predictor2name`.
3. **`_bootstrap`**: for each training example (until enough successes), for each round:
   - Run `_bootstrap_one_example`.
   - On success, mark the example done and stop its rounds.
4. **`_train`**: for each student predictor, assign the bootstrapped demos for that predictor plus random labeled demos from the examples that did not bootstrap.

`_bootstrap_one_example(example, round_idx)`:

1. Open `dspy.context(trace=[], **teacher_settings)` so this run records its trace in isolation.
2. From round 1 on, copy the LM with a fresh `rollout_id` and `temperature=1.0`, to bypass the cache and get different outputs.
3. Temporarily remove `example` from each teacher predictor's demos (to avoid leaking the answer).
4. Run `teacher(**example.inputs())`.
5. Restore the demos.
6. Score with `metric(example, prediction, trace)`. If `metric_threshold` is not `None`, success is `score >= threshold`; otherwise success is the metric's truthiness. No metric means success.
7. On success, turn each trace entry `(predictor, inputs, outputs)` into `dspy.Example(augmented=True, **inputs, **outputs)` and attach it to that predictor's list. If a predictor appears several times in one example, it keeps one of them, chosen with a seeded coin flip.
8. On an exception, increment `error_count`; re-raise once it reaches `max_errors` (or `settings.max_errors`), otherwise log and continue.

After bootstrapping, `student._compiled = True` and the student is returned.

### 4. bootstrap_trace_data

`bootstrap_trace_data(program, dataset, metric, ...)` is the lower-level collector used by finetuning and GEPA. It patches `program.forward` with a wrapper that:

- Runs the program inside `dspy.context(trace=[])`.
- Returns `(prediction, trace copy)`.

On `AdapterParseError`, it builds a `FailedPrediction(completion_text, format_reward)` instead of crashing, so a bad format becomes a low score rather than a lost example. With `capture_crashes=True`, other exceptions are captured too. `Evaluate` then runs the patched program over the dataset and produces `TraceData` entries: `example_ind`, `example`, `prediction`, `trace`, `score`.

### 5. Random search and Optuna

`BootstrapFewShotWithRandomSearch` evaluates a sequence of candidate programs:

- seed `-3`: zero-shot (no demos)
- seed `-2`: labeled few-shot only
- seed `-1`: bootstrap on the unshuffled trainset
- seed `0..num_candidate_programs-1`: shuffle with that seed, pick a random number of bootstrapped demos, bootstrap

Each candidate is evaluated on `valset` (or trainset) with `Evaluate`, and the best score wins. `stop_at_score` and `restrict` cut the search short.

`BootstrapFewShotWithOptuna` runs the same idea but lets Optuna suggest the number of demos per predictor, trial by trial.

### 6. KNNFewShot

`KNNFewShot(k, trainset, vectorizer, **bootstrap_args)` compiles once, then replaces the compiled program's `forward` with a method that:

1. Embeds the current inputs and finds k nearest trainset examples (`dspy.KNN`, section 11).
2. Runs `BootstrapFewShot` on that small set.
3. Calls the freshly compiled program on the inputs.

Demos are therefore chosen per call, not once.

### 7. InferRules

`InferRules.num_candidates` times:

1. Deep-copy the bootstrapped program.
2. For each predictor, ask `RulesInductionProgram` (a `ChainOfThought` over examples) for natural-language rules.
3. Append the rules to the predictor's instructions.
4. Score the candidate on `valset` with `Evaluate`.
5. Keep the best.

If the examples do not fit the context window, it drops examples one by one and retries.

### 8. Ensemble

`Ensemble(reduce_fn=..., size=...).compile(programs)` returns an `EnsembledProgram` module whose `forward` runs every program (or a random sample of `size`) and applies `reduce_fn`, for example `dspy.majority`. `deterministic=True` is not implemented and asserts.

```mermaid
sequenceDiagram
    participant O as BootstrapFewShot
    participant S as student
    participant T as teacher
    participant M as metric
    O->>S: reset_copy()
    O->>T: deepcopy + LabeledFewShot demos
    loop each training example
        O->>T: run example.inputs() with trace=[]
        T-->>O: prediction + trace
        O->>M: metric(example, prediction, trace)
        M-->>O: score
        alt score passes
            O->>O: keep trace demos per predictor
        else fails
            O->>O: count error or skip
        end
    end
    O->>S: assign bootstrapped + labeled demos
    O-->>S: _compiled = True
```

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `Teleprompter` | `teleprompt.py` | `compile(...)` interface, `get_params()` returns `__dict__`. |
| `BootstrapFewShot` | `bootstrap.py` | `metric`, `metric_threshold`, `max_bootstrapped_demos`, `max_labeled_demos`, `max_rounds`, `max_errors`, `student`, `teacher`, `name2predictor`, `predictor2name`, `name2traces`, `validation`. |
| `TraceData` | `bootstrap_trace.py` | TypedDict: `example_ind`, `example`, `prediction`, `trace`, `score`. |
| `FailedPrediction` | `bootstrap_trace.py` | `completion_text`, `format_reward`. |

## Pseudocode

```python
# simplified from BootstrapFewShot
def compile(self, student, *, teacher=None, trainset):
    self.student = student.reset_copy()
    self.teacher = (teacher or student).deepcopy()
    if self.max_labeled_demos:
        self.teacher = LabeledFewShot(self.max_labeled_demos).compile(self.teacher, trainset=trainset)
    self._map_predictors(self.student, self.teacher)

    for example in trainset:
        if len(bootstrapped) >= self.max_bootstrapped_demos:
            break
        for round in range(self.max_rounds):
            with dspy.context(trace=[], **self.teacher_settings):
                prediction = self.teacher(**example.inputs())
                trace = dspy.settings.trace
                score = self.metric(example, prediction, trace) if self.metric else True
            if score:
                for predictor, inputs, outputs in trace:
                    self.name2traces[name_of(predictor)].append(dspy.Example(**inputs, **outputs))
                break

    for name, predictor in self.student.named_predictors():
        predictor.demos = self.name2traces[name][: self.max_bootstrapped_demos] + sample_labeled
    self.student._compiled = True
    return self.student
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `metric` | constructor | Scoring function; decides which traces are kept. |
| `metric_threshold` | constructor | Minimum numeric score to accept. |
| `max_bootstrapped_demos` | `BootstrapFewShot` | Cap on trace-derived demos per predictor. |
| `max_labeled_demos` | `BootstrapFewShot` | Cap on plain labeled demos. |
| `max_rounds` | `BootstrapFewShot` | Retries per example at temperature 1.0. |
| `teacher_settings` | `BootstrapFewShot` | Extra `dspy.context` settings for the teacher run. |
| `max_errors` | constructor | Error budget before raising. |
| `num_candidate_programs` | random search | Number of seeded candidates. |
| `stop_at_score`, `restrict` | random search | Early stop and candidate filter. |
| `k` | `KNNFewShot` | Neighbors per input. |
| `vectorizer` | `KNNFewShot` | `Embedder` or callable used for similarity. |
| `num_candidates`, `num_rules` | `InferRules` | Search width and rules requested. |
| `reduce_fn`, `size` | `Ensemble` | How to combine outputs, and how many programs per call. |

## How it connects

- **From modules** (section 02): uses `reset_copy`, `deepcopy`, `named_predictors`, `predictors`, `_compiled`.
- **From signatures** (section 01): compares `signature.equals` and writes demos.
- **To evaluation** (section 11): random search, InferRules and bootstrap tracing all call `Evaluate`.
- **To LM settings** (section 06): uses `dspy.context(trace=...)` and `track_usage` indirectly.
- **To instruction optimizers** (section 08): `COPRO`, `MIPROv2` and `SIMBA` build on the bootstrap step.
- **To finetuning** (section 10): `BootstrapFinetune` and `GRPO` use `bootstrap_trace_data`.

## Not confirmed

- None.
