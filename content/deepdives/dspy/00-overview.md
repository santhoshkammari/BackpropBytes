# DSPy, the whole system: a deep dive from the code

> Source: DSPy at commit `7137cc4` (`7137cc4306e2414fcb9def5d9979810c9a6f9c9c`, 19 Dec 2026, version 3.5.1). Every claim in this guide comes from reading that code. Where something could not be confirmed, the section says so under "Not confirmed".

## How this guide was made

1. We cloned the DSPy repo and indexed every file (189 of DSPy's own Python files, plus the vendored provider layer).
2. We cut the code into 13 subsystems, from signatures at the core to sandboxes at the edge.
3. Each section was written against the pinned checkout: read the file, trace the call path, then write.
4. A final section maps the whole source tree.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What DSPy is, in one line

DSPy is a framework for writing programs that call language models, where the prompts are *declared* (signatures) instead of hand-written, and *optimizers* improve the prompts and demos automatically.

```mermaid
flowchart LR
    DEV["developer writes a program"] --> SIG["Signature: question -> answer"]
    SIG --> MOD["Module: Predict, ChainOfThought, ReAct"]
    MOD --> RUN["program runs"]
    RUN --> DATA["traces + scores"]
    DATA --> OPT["optimizer: MIPROv2, GEPA, BootstrapFinetune"]
    OPT --> NEW["new instructions, demos or weights"]
    NEW --> MOD
```

## The 5 big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **Signature as a pydantic model** | A task is a class with typed input and output fields. It is a pydantic model, so validation and JSON schemas come free. | §01 |
| **Modules compose predictors** | `Predict` is one LM call. `ChainOfThought`, `ReAct`, `Refine` and others wrap it. A `Module` tree can be traversed, saved, copied and optimized. | §02, §03 |
| **Adapters own the prompt format** | The signature does not say how it is rendered. `ChatAdapter`, `JSONAdapter` and `XMLAdapter` turn fields into text or native structured output, and parse it back. | §04 |
| **One execution path for every model** | `LM` plus one-attempt *engines* handle HTTP, retries, caching, streaming and errors, whether the backend is OpenAI, a local SGLang server or something else. | §05 |
| **Optimizers search, they don't guess** | Bootstrapping, instruction search (COPRO, MIPROv2, SIMBA), reflective evolution (GEPA) and finetuning (BootstrapFinetune, GRPO) all score candidates with the same `Evaluate` harness. | §07 to §11 |

## The call path, in one diagram

```mermaid
sequenceDiagram
    participant U as user program
    participant M as Module.__call__
    participant P as Predict.forward
    participant A as Adapter
    participant L as LM
    participant E as Engine
    U->>M: module(**inputs)
    M->>M: callbacks, caller_modules, usage tracking
    M->>P: forward(**inputs)
    P->>P: preprocess: demos, signature, config
    P->>A: format(signature, demos, inputs)
    A-->>P: messages + tool schemas
    P->>L: __call__(messages)
    L->>E: one attempt
    E-->>L: completion or error
    L-->>P: completion (+ usage, cost)
    P->>A: parse(signature, completion)
    A-->>P: fields dict
    P-->>M: Prediction
    M-->>U: Prediction
```

## The 14 sections

| Section | Title | What it covers |
| - | - | - |
| §01 | Signatures | `Signature`, `SignatureMeta`, field metadata, string parsing, immutable editing. |
| §02 | Modules and data | `Module`, `Parameter`, `Example`, `Prediction`, `History`, saving and copying. |
| §03 | The Predict call path | `Predict.forward`: preprocess → adapter → LM → parse → trace. |
| §04 | Adapters | `ChatAdapter`, `JSONAdapter`, `XMLAdapter`, `TwoStepAdapter`, BAML, field types, tools. |
| §05 | LM clients | `LM`, `BaseLM`, engines, retries, streaming, cache, cost, embeddings, providers. |
| §06 | Runtime: settings, cache, callbacks | Contextvar overrides, `configure`, cache keys, callback events, usage tracking. |
| §07 | Teleprompters | `Teleprompter` base, `LabeledFewShot`, bootstrap families, `KNNFewShot`, `Ensemble`, trace collection. |
| §08 | Instruction optimizers | `COPRO`, `MIPROv2`, `SIMBA`, `InferRules`, `BetterTogether`, proposers. |
| §09 | GEPA | Reflective evolutionary search, `DspyAdapter`, Pareto frontier, Flex code optimization. |
| §10 | Finetuning and RL | `BootstrapFinetune`, `GRPO`, `Provider`, `TrainingJob`, `ReinforceJob`. |
| §11 | Evaluation and metrics | `Evaluate`, `ParallelExecutor` semantics, classic metrics, LLM judges. |
| §12 | Tools, ReAct and retrieval | `Tool`, `ToolCalls`, `ReAct`, `KNN`, `Retrieve`, `Embeddings`, vector-store RMs. |
| §13 | Sandboxed execution and streaming | Interpreters (local and Deno/Pyodide), guest shims, pooling, `streamify`, concurrency helpers. |
| §14 | The source tree | Folder-by-folder map with file and line counts. |

## How to read this guide

- **New to DSPy?** Read §01, §02, §03 in order. That is the whole call path.
- **Debugging a prompt?** §01 and §04.
- **Debugging a model call?** §05 and §06.
- **Making a program better?** §07, then §08 or §09, and §11 for how scores are measured.
- **Training weights?** §10.
- **Building an agent?** §12 and §13.

## What is deliberately out of scope

- The vendored `lm15` provider layer is treated as a boundary (§05), not read line by line.
- Individual dataset loaders (§14 lists them) are not covered.
- The documentation site and examples are not part of the source analysis.

## Not confirmed

- None.
