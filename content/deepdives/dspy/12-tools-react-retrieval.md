# 12. Tools, ReAct and retrieval: acting on the world

> Scope: `dspy/adapters/types/tool.py`, `dspy/predict/react.py`, `dspy/predict/knn.py`, `dspy/retrievers/` (`retrieve.py`, `embeddings.py`, `databricks_rm.py`, `weaviate_rm.py`). Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    PY["python function, MCP tool or LangChain tool"] --> TOOL["Tool(name, desc, args, func)"]
    TOOL --> SCHEMA["as_function_tool() -> one JSON schema"]
    SCHEMA --> REACT["ReAct loop"]
    REACT --> LM["LM turn: thought + tool_calls"]
    LM --> TC["ToolCalls"]
    TC --> RUN["Tool.__call__(**args)"]
    RUN --> TCR["ToolCallResults (value or error)"]
    TCR --> HIST["history event appended"]
    HIST --> REACT
    LM --> SUBMIT["submit(...) -> final outputs"]
    SUBMIT --> PRED["Prediction + history + termination_reason"]
```

Retrieval is the other way a program reaches outside itself: `Retrieve` asks the configured retriever model (`settings.rm`), `Embeddings` searches a local corpus, and `KNN` finds similar training examples for few-shot demos.

## What this part does

- **`Tool`** wraps a Python callable (or an MCP / LangChain tool) with a name, description, argument schema, and sync/async call.
- **`ToolCalls` / `ToolCallResults`** are the typed structures the adapter parses from the LM reply and passes back into the conversation.
- **`ReAct`** is the agent loop: reason, call tools, observe, repeat, then submit a final answer.
- **`KNN`** is a nearest-neighbor demo selector over a trainset.
- **`Retrieve`** is the `Parameter` that turns a query into passages using `dspy.settings.rm`.
- **`Embeddings`** is a local vector retriever with FAISS for large corpora.
- **`DatabricksRM` / `WeaviateRM`** adapt hosted vector stores to the retriever-model interface.

## File map

| Path | What it holds |
| - | - |
| `adapters/types/tool.py` | `Tool`, `ToolCalls`, `ToolCallResults`, `_MCPToolClient`, MCP and LangChain conversion. |
| `predict/react.py` | `ReAct`, signature construction, the loop, forced submit, history helpers. |
| `predict/knn.py` | `KNN`. |
| `retrievers/retrieve.py` | `Retrieve`, `single_query_passage`. |
| `retrievers/embeddings.py` | `Embeddings`, `EmbeddingsWithScores`. |
| `retrievers/databricks_rm.py` | `DatabricksRM`, `Document`. |
| `retrievers/weaviate_rm.py` | `WeaviateRM`. |

## How it works, step by step

### 1. Tool

`Tool(func, name=None, desc=None, args=None)`:

- If `func` is a plain function, `_parse_function` reads its name, docstring and type hints to build the description and the argument schema.
- `args` maps each argument name to `{type, desc, required}`; missing entries are filled from the signature.
- `_validate_and_parse_args` checks required arguments and coerces values (for example a JSON string into a list).
- `as_function_tool()` produces the OpenAI-style declaration `{type: "function", function: {name, description, parameters}}` that adapters send to native tool-calling models.
- `__call__` runs the function. If it is a coroutine, `_run_async_in_sync` runs it on a fresh event loop (or a worker thread when a loop is already running). `acall` is the native async path.
- `from_mcp_tool(mcp_tool, mcp_client)` and `from_langchain(tool)` build tools from other ecosystems.

### 2. ToolCalls and ToolCallResults

`ToolCalls` is a pydantic model holding a list of calls, each with `name`, `args` and an optional `id`. It knows how to:

- `from_dict_list`: parse the raw list from the LM.
- `format`: render back to the provider shape.
- `validate_input`: reject malformed arguments with a readable error.

`ToolCallResults` pairs each call with its result: `from_tool_calls_and_values` builds it, and each entry records `value` and `is_error`. Errors are values, not exceptions, so the model can see what went wrong and try again.

### 3. ReAct

`ReAct(signature, tools, max_iters=10)` takes a user signature and a list of tools (functions, `Tool`s, `dspy.Tool`s, or MCP tools).

Construction:

- `_make_react_signature` builds an inner signature: the original inputs and outputs, plus `tool_calls` as an output and `history` / `tools` / `turn_budget` as inputs.
- A `submit` tool is added automatically; its arguments are the user's output fields.
- Reserved names (`history`, `termination_reason`, `tools`, `turn_budget`) are rejected in the user signature, because ReAct injects or returns them.

The loop in `forward` (and `aforward`):

1. For `turn_index` in `range(max_iters)`: call the inner `self.react` `Predict` with `history`, the tool declarations, and `turn_budget` inputs.
2. Parse `pred.tool_calls` into `ToolCalls`. A parse failure, a `ValueError`, or a context-window error ends the loop with a `termination_reason` (`parse_error`, `context_window_exceeded`).
3. No tool calls → `empty_tool_calls`, end the loop.
4. Otherwise `_execute_tool_calls` runs each tool and builds `ToolCallResults`. If one of the calls was `submit`, the final outputs are taken from it and returned immediately.
5. Append a history event (inputs, thought, calls, results) and continue.

If the loop runs out (max iterations, parse error, context overflow), ReAct makes one last call with `tool_choice` forced to `submit`. If that also fails, it raises `ValueError` with the tool errors. The returned `Prediction` carries `history` and `termination_reason`.

```mermaid
sequenceDiagram
    participant R as ReAct
    participant P as inner Predict
    participant L as LM
    participant T as Tool
    R->>P: history, tools, inputs, turn_budget
    P->>L: prompt with tool schemas
    L-->>P: thought + tool_calls
    P-->>R: Prediction(tool_calls)
    R->>T: __call__(**args) per call
    T-->>R: value or error
    alt submit called
        R-->>R: return final outputs
    else more turns
        R->>R: append history event
        R->>P: next turn
    end
    Note over R: max_iters or parse error -> forced submit
```

### 4. KNN

`KNN(k, trainset, vectorizer)`:

- On init, each example is turned into a string from its input keys (`"key: value | key: value"`) and embedded once.
- On call, the query kwargs are turned into the same string shape, embedded, dotted against the stored vectors, and the top `k` indices are returned as the original `Example`s.
- Use it as a demo selector: `KNNFewShot(knn, k, trainset)` in the optimizer (section 07) feeds the result into a few-shot optimizer.

### 5. Retrieve

`Retrieve(k=3)` is a `Parameter`, not a `Module`:

- `input_variable = "query"`, `desc = "takes a search query and returns ... passages"`, so it can be inserted into a signature as a field.
- `forward(query, k=None, **kwargs)` asserts `dspy.settings.rm` is set, calls `rm(query, k=k, **kwargs)`, normalizes the result to a list, takes each passage's `long_text`, and returns `Prediction(passages=[...])`.
- `single_query_passage(passages)` merges a list of passage dicts into one `Prediction`, renaming `long_text` to `passages`.
- `dump_state` / `load_state` save just `k`, so a compiled program serializes cleanly.

A retriever model (an `RM`) is any object with that call shape. `DatabricksRM` and `WeaviateRM` are the two shipped adapters; both take a query, a `k`, and optional filters, and return objects with a `long_text` field.

### 6. Embeddings

`Embeddings(corpus, embedder, k=5, brute_force_threshold=20_000, normalize=True)`:

- Embeds the whole corpus at init (normalized by default).
- Small corpora (at or below the threshold) use brute-force cosine search.
- Large corpora build a FAISS index once and use it for candidate retrieval, then re-rank exactly.
- `forward(query)` returns the top-`k` passages; `EmbeddingsWithScores` also returns similarity scores.
- `save(path)` / `load(path)` / `from_saved(path)` persist the index so the corpus is not re-embedded.
- Caching is refused (`assert cache is False`), because the corpus embedding is the expensive part and the index already holds it.

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `Tool` | `adapters/types/tool.py` | `name`, `desc`, `args`, `func`; methods `format`, `as_function_tool`, `__call__`, `acall`. |
| `ToolCalls` | `adapters/types/tool.py` | `tool_calls`: list of calls with `name`, `args`, `id`. |
| `ToolCallResults` | `adapters/types/tool.py` | One entry per call: `value`, `is_error`. |
| `ReAct` | `predict/react.py` | `signature`, `tools`, `max_iters`, inner `react` predictor; returns `history`, `termination_reason`. |
| `KNN` | `predict/knn.py` | `k`, `trainset`, `embedding`, `trainset_vectors`. |
| `Retrieve` | `retrievers/retrieve.py` | `k`, `callbacks`; `name = "Search"`, `input_variable = "query"`. |
| `Embeddings` | `retrievers/embeddings.py` | `corpus`, `embedder`, `k`, `normalize`, `corpus_embeddings`, FAISS index. |
| `DatabricksRM` | `retrievers/databricks_rm.py` | Index name, endpoint, columns, `k`; `forward` returns `Document`s. |

## Pseudocode

```python
# simplified from ReAct.forward
def forward(self, **input_args):
    max_iters = input_args.pop("max_iters", self.max_iters)
    history = _coerce_history(input_args.pop("history", None))
    for turn_index in range(max_iters):
        pred = self.react(history=history, tools=list(self.tools.values()),
                          turn_budget=..., **inputs)
        tool_calls = _coerce_tool_calls(pred.tool_calls)
        if not tool_calls.tool_calls:
            break
        results, final = self._execute_tool_calls(tool_calls)
        _append_history_event(history, event(inputs, pred, tool_calls, results))
        if final is not None:
            return Prediction(**final, history=history, termination_reason="submit")
    return self._forced_submit(history, inputs, break_reason)

# simplified from Retrieve.forward
def forward(self, query, k=None, **kwargs):
    assert dspy.settings.rm, "No RM is loaded."
    passages = dspy.settings.rm(query, k=k or self.k, **kwargs)
    return Prediction(passages=[p.long_text for p in passages])
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `max_iters` | `ReAct` | Maximum reasoning turns before a forced submit. |
| `tools` | `ReAct` | Functions, `Tool`s, MCP tools, or LangChain tools. |
| `k` | `Retrieve`, `KNN`, `Embeddings` | Number of passages or neighbors. |
| `rm` | `dspy.settings` / `dspy.configure` | The retriever model `Retrieve` calls. |
| `embedder` | `Embeddings`, `KNN` | Any callable mapping texts to vectors (`dspy.Embedder`). |
| `brute_force_threshold` | `Embeddings` | Corpus size below which no FAISS index is built. |
| `normalize` | `Embeddings` | L2-normalize vectors (cosine similarity). |

## How it connects

- **From signatures** (section 01): `ReAct` derives its inner signature from the user's; `Retrieve` is a `Parameter` that plugs into a signature field.
- **From modules** (section 02): `ReAct` is a `Module`; `Retrieve` is a `Parameter` that `Module.named_parameters` collects.
- **From the predict path** (section 03): every ReAct turn is one `Predict` call.
- **From adapters** (section 04): `ToolCalls` is an adapter type, so native tool calling and text-parsed tool calls share one structure.
- **From LM clients** (section 05): tool declarations travel in the request; `dspy.Embedder` is the embedding client.
- **To optimizers** (section 07): `KNNFewShot` uses `KNN` to pick demos.

## Not confirmed

- None.
