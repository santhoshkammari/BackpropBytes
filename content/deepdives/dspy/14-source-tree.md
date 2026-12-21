# 14. The source tree: where everything lives

> Scope: the whole `dspy/` package at commit 7137cc4, with counts from a checkout of that commit.

## In one picture

```mermaid
flowchart TD
    API["dspy/__init__.py: the public API"] --> SIG["signatures/"]
    API --> MOD["primitives/module.py"]
    MOD --> PRED["predict/predict.py"]
    PRED --> AD["adapters/"]
    AD --> LM["clients/lm.py"]
    LM --> ENG["clients/engines/"]
    ENG --> HTTP["dspy/_vendor/lm15 + clients/_litellm.py"]
    API --> OPT["teleprompt/"]
    OPT --> EV["evaluate/"]
    OPT --> PROP["propose/"]
    API --> RET["retrievers/"]
    API --> STR["streaming/"]
    API --> PRI["primitives/ (code interpreters, example, prediction)"]
    API --> UTL["utils/ (settings live in dsp/utils)"]
    API --> DS["datasets/"]
```

DSPy is a small core with a wide surface: one call path (signature → module → predict → adapter → LM) and many optimizers built on top of it.

## What this part does

This section is the map. It says which folder owns what, how big each one is, and which earlier section covers it. Use it to find a file from a symptom ("the prompt looks wrong", "the cache returned stale data") instead of reading the tree top to bottom.

## How it works, step by step

### 1. Size

At commit 7137cc4 the package has 270 Python files and 81,719 lines. 81 files are the vendored `lm15` provider layer under `dspy/_vendor/lm15`; the other 189 files (40,467 lines) are DSPy's own code. The rest of the tree is JavaScript (`primitives/runner.js`), the Mermaid-free assets of the repo, and documentation.

### 2. Top level

| Entry | What it is |
| - | - |
| `dspy/__init__.py` | The public API: exports `Predict`, `Module`, `Signature`, `LM`, `configure`, the optimizers, tools and retrievers. |
| `dspy/_lazy.py` | Lazy module loading, so `import dspy` stays fast. |
| `dspy/lm15.py` | The boundary to the vendored LM provider layer. |
| `dspy/__metadata__.py` | Version and model metadata. |

### 3. Folders, by role

| Folder | Files / lines | Role | Section |
| - | - | - | - |
| `signatures/` | 4 / 1062 | `Signature`, `SignatureMeta`, `InputField`/`OutputField`, parsing and validation. | 01 |
| `primitives/` | 16 / 5924 | `Module`, `Parameter`, `Example`, `Prediction`, `History`, the code interpreters and sandbox glue. | 02, 13 |
| `predict/` | 14 / 3004 | `Predict` and the modules built on it: `ChainOfThought`, `ReAct`, `Refine`, `BestOfN`, `Parallel`, `RLM`, `Retry`, `Aggregation`, `KNN`, `Avatar`, `Flex`. | 02, 03, 09, 12, 13 |
| `adapters/` | 10 / 3280 | `Adapter` base, `ChatAdapter`, `JSONAdapter`, `XMLAdapter`, `TwoStepAdapter`, `BAMLAdapter`, decision handling. | 04 |
| `adapters/types/` | 13 / 2776 | Field types across the wire: `Tool`, `ToolCalls`, `History`, citations, reasoning, image, audio, file. | 04, 12 |
| `clients/` | 22 / 5423 | `LM`, `BaseLM`, cache, cost, embedding, errors, retries, provider interface, finetune helpers. | 05, 10 |
| `clients/engines/` | 9 / 991 | One-attempt engines: `base`, `litellm_engine`, `lm15_engine`, `dummy_engine`, streaming, lifecycle, error mapping. | 05 |
| `clients/model_metadata/` | 1 / 184 | Model capability metadata. | 05 |
| `dsp/` + `dsp/utils/` | 6 / 1076 | Legacy location: `settings.py` (contextvars overrides, global config), `utils.py`, `colbertv2.py`, `dpr.py`. | 06 |
| `evaluate/` | 4 / 900 | `Evaluate`, `EvaluationResult`, classic metrics, LLM-as-judge metrics. | 11 |
| `teleprompt/` | 20 / 5325 | The optimizers: bootstrap, MIPROv2, COPRO, SIMBA, Grpo, `BetterTogether`, `Ensemble`, and the base `Teleprompter`. | 07, 08, 09, 10 |
| `teleprompt/gepa/` | 5 / 2211 | GEPA adapter, proposers and Flex code optimization. | 09 |
| `teleprompt/reanchor/` | 3 / 444 | Re-anchoring helpers. | 08 |
| `propose/` | 5 / 723 | Instruction and demo proposers (`GroundedProposer`, dataset summary). | 08 |
| `retrievers/` | 5 / 935 | `Retrieve`, `Embeddings`, `DatabricksRM`, `WeaviateRM`. | 12 |
| `streaming/` | 4 / 1065 | `streamify`, `StreamListener`, status messages. | 13 |
| `utils/` | 23 / 2773 | Callbacks, caching, parallelizer, asyncify/syncify, unbatchify, saving, MCP, JSON, lazy imports. | 06, 11, 13 |
| `datasets/` | 7 / 764 | Loaders for GSM8K, HotPotQA, MATH, colors and AlfWorld helpers. | — |
| `experimental/` | 1 / 13 | Experimental exports. | — |
| `core/` | 2 / 14 | Core type aliases. | — |
| `_vendor/lm15/` | 81 / 41,252 | Vendored LM provider layer (transports, login flows, provider clients). | 05 |

### 4. Follow a symptom

```mermaid
flowchart LR
    Q1["prompt text is wrong"] --> A1["adapters/ + signatures/field.py"]
    Q2["model call fails or retries"] --> A2["clients/errors.py, clients/execution.py, clients/engines/"]
    Q3["cache returned stale answer"] --> A3["clients/cache.py"]
    Q4["settings ignored in a thread"] --> A4["dsp/utils/settings.py, utils/parallelizer.py"]
    Q5["optimizer picks a bad program"] --> A5["teleprompt/ + evaluate/evaluate.py"]
    Q6["demo selection"] --> A6["predict/knn.py, teleprompt/bootstrap.py"]
    Q7["tool call did not run"] --> A7["adapters/types/tool.py, predict/react.py"]
    Q8["streamed text is cut"] --> A8["streaming/streaming_listener.py, adapters/"]
    Q9["code execution hangs"] --> A9["primitives/local_interpreter.py, primitives/python_interpreter.py"]
```

### 5. Import direction

The dependency order is mostly one way:

- `signatures` knows nothing about programs.
- `primitives` (module, example, prediction) depends on signatures.
- `predict` depends on primitives, signatures and adapters.
- `adapters` depend on signatures and the LM request shapes.
- `clients` sit under everything that talks to a model.
- `teleprompt`, `evaluate`, `propose` and `retrievers` are consumers of the core.
- `utils` is shared leaf code; `dsp/utils/settings.py` is imported by nearly everything.

That shape is why every earlier section could point at a small set of files.

## Key data structures

| Name | File | Meaning |
| - | - | - |
| Public API | `dspy/__init__.py` | What users import. |
| Settings | `dsp/utils/settings.py` | Global config plus contextvar overrides. |
| Module tree | `primitives/module.py` | Programs, predictors and parameters. |

## Pseudocode

```python
# the shape of an import graph, not runnable code
signatures            # no deps
primitives   -> signatures
adapters     -> signatures, adapters.types
clients      -> (wire only)
predict      -> primitives, signatures, adapters, clients
teleprompt   -> predict, evaluate, propose
evaluate     -> primitives, utils.parallelizer
retrievers   -> primitives, clients (embedder)
streaming    -> primitives, adapters, dsp.utils.settings
```

## Knobs

There is no runtime knob here. The practical knobs of the tree are:

| Choice | Effect |
| - | - |
| Import from `dspy` rather than a submodule | Uses the stable public API. |
| Read `dsp/utils/settings.py` first | Explains most "why did it behave differently" questions. |
| Read `adapters/` and `signatures/` together | Explains most "why does the prompt look like that" questions. |
| Read `clients/execution.py` and `clients/engines/` together | Explains most "why did the call fail or retry" questions. |

## How it connects

Every earlier section is a branch of this tree:

- Sections 01 to 06 are the core: signatures, modules, predict, adapters, LM clients, settings.
- Sections 07 to 11 are the learning layer: teleprompters, instruction optimizers, GEPA, finetuning/RL, evaluation.
- Sections 12 and 13 are the outer edges: tools/retrieval and sandbox/streaming/concurrency.

## Not confirmed

- None.
