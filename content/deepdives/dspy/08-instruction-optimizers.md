# 08. Instruction optimizers: COPRO, MIPROv2, SIMBA and the meta-optimizers

> Scope: `dspy/teleprompt/` (`copro_optimizer.py`, `mipro_optimizer_v2.py`, `simba.py`, `simba_utils.py`, `avatar_optimizer.py`, `bettertogether.py`, `signature_opt.py`, `utils.py`) and `dspy/propose/` (`propose_base.py`, `grounded_proposer.py`, `dataset_summary_generator.py`, `utils.py`). Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    B["BootstrapFewShot (section 07)"] --> CO["COPRO: rewrite instructions, evaluate each"]
    B --> MI["MIPROv2: bootstrap demos + propose instructions + Optuna search"]
    B --> SI["SIMBA: sample batches, find hard examples, add rules or demos"]
    SI --> AV["AvatarOptimizer: feedback from good vs bad runs"]
    CO --> BT["BetterTogether: run prompt and weight optimizers in sequence"]
    MI --> BT
    SI --> BT
    BT --> FT["BootstrapFinetune (section 10)"]
    PP["GroundedProposer"] --> MI
    SO["SignatureOptimizer (deprecated)"] --> CO
```

All instruction optimizers do the same outer loop: make a candidate program, score it on a validation set, keep the best. They differ in how they propose candidates and how much budget they spend.

## What this part does

Demo-based optimizers (section 07) only fill the `demos` list. Instruction optimizers also rewrite `signature.instructions` (and sometimes the output field prefix). This changes the prompt itself, so it can help even with zero demos.

Inputs: a student program, a trainset, a metric, often a valset, and a prompt LM separate from the task LM. Output: a compiled program, usually with `candidate_programs` and statistics attached.

## File map

| Path | What it holds |
| - | - |
| `teleprompt/copro_optimizer.py` | `COPRO`, `BasicGenerateInstruction`, `GenerateInstructionGivenAttempts`. |
| `teleprompt/mipro_optimizer_v2.py` | `MIPROv2`: dataset setup, demo bootstrapping, instruction proposal, Optuna parameter search, full evaluation. |
| `teleprompt/simba.py` | `SIMBA`: mini-batch sampling, hard-example detection, candidate generation. |
| `teleprompt/simba_utils.py` | `wrap_program`, `append_a_demo`, `append_a_rule`, `prepare_models_for_resampling`. |
| `teleprompt/avatar_optimizer.py` | `AvatarOptimizer`, `Comparator`, `FeedbackBasedInstruction`, `EvalResult`. |
| `teleprompt/bettertogether.py` | `BetterTogether`: strategy sequencing. |
| `teleprompt/signature_opt.py` | `SignatureOptimizer`: deprecated alias of `COPRO`. |
| `teleprompt/utils.py` | `create_minibatch`, `create_n_fewshot_demo_sets`, `eval_candidate_program`, `get_signature`, `set_signature`, `save_candidate_program`. |
| `propose/grounded_proposer.py` | `GroundedProposer`: makes instruction candidates from program code, data summary, tips and demos. |
| `propose/dataset_summary_generator.py` | `create_dataset_summary`: a short description of the training data. |

## How it works, step by step

### 1. COPRO: coordinate ascent over instructions

`COPRO(breadth=10, depth=3, init_temperature=1.4)`:

1. Deep-copy the student and build an `Evaluate` over `trainset`.
2. For each predictor, generate `breadth - 1` instruction/prefix pairs with `BasicGenerateInstruction`, and keep the current instruction as one more candidate.
3. For each depth:
   - For each predictor, apply each candidate instruction with `signature.with_instructions(...).with_updated_fields(last_field, prefix=...)` on a clone.
   - Evaluate the clone on the trainset and record the score.
   - Keep the best candidate for that predictor, so the next predictor is evaluated on top of it.
4. If not the last depth, generate a new batch with `GenerateInstructionGivenAttempts`, which sees the past attempts and their scores.
5. At the end, sort all evaluated candidates by score, drop duplicates (same instructions and prefix at the same score), and return the best program. It carries `candidate_programs` and `total_calls`.

`SignatureOptimizer` is a deprecated subclass that maps `devset` to `trainset`.

### 2. MIPROv2: the three-step optimizer

`MIPROv2(metric, auto="light"|"medium"|"heavy"|None, num_candidates, num_trials, ...)`.

`compile(student, trainset, valset=None, num_trials=None, ...)`:

1. **Set hyperparameters.** With `auto`, the presets are `light: n=6, val=100`, `medium: n=12, val=300`, `heavy: n=18, val=1000`. The number of Optuna trials is `max(2 * num_vars * log2(n), 1.5 * n)`, where `num_vars` counts predictors (times two when few-shot is optimized). Without `auto`, you must pass `num_candidates` and `num_trials`.
2. **Bootstrap demos** (`_bootstrap_fewshot_examples`): runs `BootstrapFewShot` once, then builds several few-shot sets from its traces (`create_n_fewshot_demo_sets`).
3. **Propose instructions** (`_propose_instructions`): calls `GroundedProposer` for each predictor. The proposer can see the program code (`program_aware_proposer`), a dataset summary (`data_aware_proposer`), strategy tips (`tip_aware_proposer`) and the few-shot demos (`fewshot_aware_proposer`).
4. **Search parameters** (`_optimize_prompt_parameters`): creates an Optuna study with `TPESampler(seed=seed, multivariate=True)` maximizing the metric. Each trial chooses, per predictor, one instruction candidate and one demo set. Trials run on minibatches (size 35 by default) and are re-evaluated on the full validation set every `minibatch_full_eval_steps`. The best trial's program is returned.

The objective is exactly the program with those choices, scored by `Evaluate`.

### 3. SIMBA: introspective mini-batch ascent

`SIMBA(metric, bsize=32, num_candidates=6, max_steps=8, max_demos=4)`.

The loop:

1. Sample a mini-batch of training examples.
2. Run the current program on them and collect scores plus traces.
3. Find examples with high output variability or low scores: these are the "hard" ones.
4. Generate candidate programs with two strategies (`simba_utils`):
   - `append_a_demo`: add a successful example as a demo.
   - `append_a_rule`: ask the LM to write a rule from the failures and append it to the instructions.
5. Evaluate candidates, keep the best, and repeat for `max_steps`.

It maintains `program_scores` for running averages and logs each trial in `trial_logs`.

### 4. AvatarOptimizer: feedback from contrasts

`AvatarOptimizer` targets programs that use `Avatar` (tool-using modules). It:

1. Runs the program on a set of examples (`process_example`).
2. Splits results into positive and negative by score (`_get_pos_neg_results`).
3. Asks the `Comparator` signature to describe what differs between them.
4. Asks `FeedbackBasedInstruction` to rewrite the instruction from that feedback.
5. Keeps the new instruction and repeats for `max_iters`.

It is a small, feedback-driven instruction optimizer rather than a search over many candidates.

### 5. BetterTogether: a meta-optimizer

`BetterTogether(metric, p=..., w=...)` takes one prompt optimizer (`p`) and one weight optimizer (`w`). `compile(student, trainset, strategy="p" or "pw" or "wp", valset=...)`:

1. Prepares the student and teacher and splits the data.
2. Runs each optimizer in the order named by the strategy string, feeding the output of one into the next.
3. Evaluates the result of each step on the valset, and returns the best program if a valset was given, else the last one.

The point is that prompt optimization and finetuning help each other: prompt optimization discovers a good task decomposition, and finetuning specializes the model to execute it.

### 6. GroundedProposer

`GroundedProposer` is the instruction generator behind MIPROv2. It assembles a prompt with some or all of:

- The program source code.
- A dataset summary.
- Tips (a `TIPS` dict: `creative`, `simple`, `description`, `high_stakes`, `persona`).
- Few-shot examples.

and asks the LM for a new instruction, keeping a history of up to 5 past attempts.

```mermaid
sequenceDiagram
    participant U as User
    participant M as MIPROv2
    participant B as BootstrapFewShot
    participant G as GroundedProposer
    participant O as Optuna
    participant E as Evaluate
    U->>M: compile(student, trainset, valset)
    M->>M: set auto hyperparameters
    M->>B: bootstrap demos
    B-->>M: traces -> few-shot sets
    M->>G: propose instructions per predictor
    G-->>M: instruction candidates
    loop num_trials
        O->>M: suggest instruction + demo set per predictor
        M->>E: score minibatch
        E-->>M: metric value
        M->>O: report trial value
    end
    O-->>M: best trial
    M->>E: full validation of best program
    M-->>U: best_program
```

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `COPRO` | `copro_optimizer.py` | `metric`, `breadth`, `depth`, `init_temperature`, `prompt_model`, `track_stats`. |
| `MIPROv2` | `mipro_optimizer_v2.py` | `metric`, `auto`, `num_candidates`, `seed`, `prompt_model`, `task_model`, `max_bootstrapped_demos`, `max_labeled_demos`, `metric_threshold`. |
| `SIMBA` | `simba.py` | `metric`, `bsize`, `num_candidates`, `max_steps`, `max_demos`, `strategies`. |
| `BetterTogether` | `bettertogether.py` | `metric`, prompt optimizer `p`, weight optimizer `w`. |
| `GroundedProposer` | `propose/grounded_proposer.py` | Flags for program/data/tip/fewshot awareness, `TIPS`, attempt history. |

## Pseudocode

```python
# simplified from COPRO.compile
def compile(self, student, *, trainset, eval_kwargs=None):
    module = student.deepcopy()
    evaluate = Evaluate(devset=trainset, metric=self.metric, **eval_kwargs)
    candidates = {id(p): generate(self.breadth, p.signature.instructions) for p in module.predictors()}
    for depth in range(self.depth):
        for predictor in module.predictors():
            for instruction, prefix in candidates[id(predictor)]:
                clone = module.deepcopy()
                set_signature(clone_predictor, predictor.signature.with_instructions(instruction)
                                                   .with_updated_fields(last_key, prefix=prefix))
                score = evaluate(clone).score
                record(id(predictor), (instruction, prefix), score, clone)
            apply_best(id(predictor))
        if depth < self.depth - 1:
            candidates = generate_from_attempts_and_scores()
    best = max(all_recorded, key=lambda c: c["score"])
    return best["program"]
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `breadth`, `depth` | `COPRO` | Candidates per round, rounds. |
| `init_temperature` | `COPRO` / `MIPROv2` | Creativity of the prompt LM. |
| `prompt_model`, `task_model` | `COPRO` / `MIPROv2` | Separate LM for proposing and for running the task. |
| `auto`, `num_candidates`, `num_trials` | `MIPROv2` | Budget mode or explicit budget. |
| `minibatch`, `minibatch_size`, `minibatch_full_eval_steps` | `MIPROv2` | Cheap trials, periodic full checks. |
| `program_aware_proposer`, `data_aware_proposer`, `tip_aware_proposer`, `fewshot_aware_proposer` | `MIPROv2` | What the proposer may see. |
| `bsize`, `num_candidates`, `max_steps`, `max_demos` | `SIMBA` | Batch size, candidates, steps, demo cap. |
| `strategy` | `BetterTogether` | Sequence such as `"p"`, `"pw"`, `"wp"`. |
| `seed` | all | Reproducibility. |

## How it connects

- **From section 07**: COPRO and MIPROv2 reuse `BootstrapFewShot` and its traces.
- **To signatures** (section 01): every candidate is a new signature made with `with_instructions` and `with_updated_fields`.
- **To evaluation** (section 11): each candidate is scored with `Evaluate`.
- **To section 09**: GEPA is the other large search-based instruction optimizer.
- **To section 10**: `BetterTogether` sequences a prompt optimizer with `BootstrapFinetune`, and MIPROv2's candidate programs can be finetuned.

## Not confirmed

- None.
