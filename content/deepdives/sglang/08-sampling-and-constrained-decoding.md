# 08. Sampling and constrained decoding

> Scope: `python/sglang/srt/sampling/` (`sampling_params.py`, `sampling_batch_info.py`, `sampling_params_pool.py`, `sampling_pipeline.py`, `penalties.py`, `logit_bias.py`, `grammar_mask.py`, `custom_logit_processor.py`, `verify_accept.py`, `verify_rows.py`, `stop_regex.py`, `watermarking/`), `python/sglang/srt/constrained/` (`grammar_manager.py`, `base_grammar_backend.py`, `xgrammar_backend.py`, `llguidance_backend.py`, `outlines_backend.py`, `reasoner_grammar_backend.py`). Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["Model forward: next_token_logits"] --> B["Penalties: repetition, frequency, presence, min_new_tokens"]
  B --> C["Grammar mask: JSON, regex, EBNF, structural tag"]
  C --> D["Logit bias"]
  D --> E{"Watermark?"}
  E -->|"yes"| F["Watermark apply, keep unwatermarked logits for logprobs"]
  E -->|"no"| G["Custom logit processor"]
  F --> G
  G --> H["Sanitize: NaN and inf to finite"]
  H --> I["Sampler: temperature, top-k, top-p, min-p, seed"]
  I --> J["Next token ids"]
  J --> K["Commit: penalties history, watermark state, grammar FSM"]
  L["GrammarManager: async compile and cache"] --> C
```

Sampling is not one kernel. It is a fixed pipeline of stages, each of which can edit the logits before a token is drawn. Constrained decoding is one of those stages, not a separate post-processing step: a grammar turns into a mask on the vocabulary, and the mask is applied between the penalties and the logit bias.

## What this part does

- **In:** `next_token_logits` from the model, per-request `SamplingParams`, grammar state, penalty history, and (for verify) several logits rows per request.
- **Out:** one next token id per request row, plus logprobs and top-k/top-p metadata when requested, and committed state for the next step.
- **Why it exists:** generation quality and correctness depend on the order and the exact implementation of these stages, and each request in a batch can have different parameters. The pipeline keeps that per-row bookkeeping in tensors, so one launch serves the whole batch.

## File map

| Path | One line |
| - | - |
| `sampling/sampling_params.py` | `SamplingParams` (msgspec struct): every API field, `verify(vocab_size)`, `normalize(tokenizer)`, `for_sample(i)`, reasoning helpers. |
| `sampling/sampling_batch_info.py` | `SamplingBatchInfo`: per-row tensors (temperature, top-p, top-k, min-p, penalties, seeds, grammar state), `Facts`, `from_top_ks`, `copy_for_forward`. |
| `sampling/sampling_params_pool.py` | `SamplingParamsPool` / `SamplingParamsTable`: rows admitted, written, gathered for the forward, released. |
| `sampling/sampling_pipeline.py` | `SamplingPipeline.sample`: the stage order; `VerifyStep` for speculative verify; `_adjust_before_watermark`, `_adjust_after_watermark`, `_run_stages`. |
| `sampling/penalties.py` | `PenaltyStatePool`, `PenaltyRows`, `apply` and `apply_verify`: repetition/frequency/presence/min-new-tokens from token history. |
| `sampling/logit_bias.py` | `LogitBiasEntries.parse`, `LogitBiasStore` (growable per-row store), `apply_logit_bias`. |
| `sampling/grammar_mask.py` | `build_grammar_mask`, `apply_grammar_mask`, `traverse_tree`, `_generate_token_bitmask`, `build_verify_grammar_mask`. |
| `sampling/custom_logit_processor.py` | `CustomLogitProcessor` ABC and built-ins: disallowed tokens, thinking budget, page guard, ngram bans, DeepSeek OCR no-repeat. |
| `sampling/verify_accept.py`, `verify_rows.py` | Acceptance for tree and block verify, row layout. |
| `sampling/stop_regex.py` | Validates and costs a stop regex at request time. |
| `sampling/watermarking/` | Optional watermark engine. |
| `constrained/grammar_manager.py` | `GrammarManager`: compiles grammars asynchronously, caches them, admits ready requests. |
| `constrained/base_grammar_backend.py` | `BaseGrammarObject`, `GrammarMask`, `BaseGrammarBackend`, backend registry. |
| `constrained/xgrammar_backend.py` | XGrammar implementation (default backend), including thinking-aware grammars. |
| `constrained/llguidance_backend.py`, `outlines_backend.py` | Alternative grammar engines. |
| `constrained/reasoner_grammar_backend.py` | Grammar for reasoning models that switch between think and answer spans. |

## How it works, step by step

### 1. Parameters: from JSON to rows

`SamplingParams` (`sampling_params.py`, line 223) is a msgspec struct with the API fields: `max_new_tokens`, `stop`, `stop_token_ids`, `stop_regex`, `temperature`, `top_p`, `top_k`, `min_p`, `frequency_penalty`, `presence_penalty`, `repetition_penalty`, `min_new_tokens`, `n`, `beam_width`, `json_schema`, `regex`, `ebnf`, `structural_tag`, `logit_bias`, custom params, seeds and more.

Two hooks run before use:

- `__post_init__` (line 275) copies API aliases into internal fields.
- `verify(vocab_size)` (line 343) rejects impossible combinations (e.g. top-k larger than vocab, bad stop ids) and `normalize(tokenizer)` (line 445) resolves tokenizer-dependent fields such as stop strings and their max length. `for_sample(i)` derives request `i` of an `n > 1` request.

At batch level, `SamplingParamsPool` admits requests, writes their values into `SamplingParamsTable` (temperature, top-k, seeds), gathers them by row for the forward, and releases them at the end. `SamplingBatchInfo` is the tensor view the kernels read: per-row `temperatures`, `top_ps`, `top_ks`, `min_ps`, `penalties`, `grammars`, and a `Facts` struct (`from_top_ks`, line 39) that records which stages can be skipped for this batch (`truncates()`, `edits_logits()`).

### 2. The stage order

`SamplingPipeline.sample` (`sampling_pipeline.py`, line 80) is the authority:

1. **NaN check** on `next_token_logits`.
2. **Before watermark** (`_adjust_before_watermark`, line 313), in place:
   - **penalties** (`PenaltyRows.apply`): repetition, frequency, presence penalties and `min_new_tokens` bans, computed from each request's token history;
   - **grammar mask** (`apply_grammar_mask`): fill a vocab bitmask from each request's grammar FSM and apply it;
   - **logit bias** (`apply_logit_bias`): add per-token biases.
3. **Watermark** (optional): apply the watermark, keeping the unwatermarked logits when logprobs are requested. Requests filtered by the watermark temporarily accept with `top_p=1`, `min_p=0`.
4. **After watermark** (`_adjust_after_watermark`, line 347):
   - **custom logit processor** (`apply_custom_logit_processor`): Python processors such as thinking budget, disallowed tokens, page guard;
   - **sanitize** (`_sanitize_stage`): replace NaN/inf with finite values so the sampler cannot produce garbage.
5. **Sampler** (`self.sampler`, a `Sampler` from `layers/sampler.py`): temperature, top-k, top-p, min-p, and a seeded RNG. It returns `next_token_ids` and fills logprob fields.
6. **Commit**: watermark state, penalty history (`penalties.commit(next_token_ids)`), and later the grammar FSM (`accept_token`).

`graph_token_ids` is an optimization: when a CUDA graph already sampled tokens from these logits, the stages after the watermark are skipped and those ids are used. `compute_logprobs_only` runs the before-watermark stages and asks for logprobs without sampling.

### 3. Penalties

`PenaltyStatePool` (line 127) keeps one table per request: counts of every token seen, plus the per-request penalty parameters. `PenaltyRows` gathers a batch's rows into `PenaltyTables` (`frequency`, `presence`, `repetition`, `min_new_tokens`) and applies them vectorized. For verify, `apply_verify` uses the draft tree's parent links (`_tree_parents`) so each speculative row sees the tokens on its own path, not a flat sequence.

### 4. Grammar masks

A grammar object (`BaseGrammarObject`, `base_grammar_backend.py`, line 58) is a state machine over tokens:

- `accept_token(token)`: advance.
- `rollback(k)`: undo after a rejected speculative token.
- `is_terminated()` / `finished`.
- `allocate_vocab_mask`, `fill_vocab_mask(vocab_mask, idx)`, `move_vocab_mask`, `apply_vocab_mask`: produce and apply the mask.

`build_grammar_mask` (`grammar_mask.py`, line 41) walks the batch's grammars, fills one bitmask tensor, and `apply_grammar_mask` sets masked logits to `-inf`. For verify, `build_verify_grammar_mask` (line 245) builds the mask over the draft tree.

The backends implement that interface with different engines:

- **XGrammar** (`xgrammar_backend.py`): compiled JSON schema / EBNF / regex / structural tag, with `XGrammarThinkingGrammar` for models that reason before answering.
- **llguidance** and **outlines**: alternative compilers.
- **reasoner**: wraps a grammar so it applies only during the answer span.

### 5. Grammar compilation is asynchronous

`GrammarManager` (`grammar_manager.py`, line 39) owns a `grammar_queue` (`IndexedReqList`). When a request with a grammar arrives, `process_req_with_grammar` (line 233) submits compilation to a `ThreadPoolExecutor`, gets a `Future`, and parks the request. The scheduler keeps running other work. Each step, `has_waiting_grammars()` / `get_ready_grammar_requests()` (line 299) polls the futures and moves finished requests into the waiting queue. Compilation results are cached by `(key_type, key_string)` bytes, with a byte budget (`cache_limit_bytes`), and DP/TP/PP ranks synchronize so all ranks admit the same request at the same time.

This is why a grammar request has a startup delay but does not block the GPU loop, and why `_sampling_barrier` in §03 exists: the grammar FSM must advance on the sampled tokens before the next launch.

### 6. Custom logit processors

`CustomLogitProcessor` (line 68) lets Python edit logits per row. Built-ins:

- `DisallowedTokensLogitsProcessor`;
- `ThinkingBudgetLogitProcessor` and its per-model subclasses (GLM4-MoE, Qwen3, DeepSeek-R1, Inkling): force the end-of-thinking token after a budget;
- `PageGuardState` / `_page_guard`: stop repeated markers;
- `DeepseekOCRNoRepeatNGramLogitProcessor`: ban repeated n-grams.

They are applied through `_RowEdits`, which batches force/ban edits into tensor operations.

### 7. The sampler kernel

`layers/sampler.py` holds the `Sampler`. It applies temperature, then top-k, top-p and min-p truncation, then draws with a per-row seed (deterministic when `_deterministic()`). It also computes the requested logprobs (`top_logprobs_nums`, `token_ids_logprobs`) from the pre- or post-truncation distribution as specified. `SamplingMaskRows` (`sampling_mask.py`) can record the surviving support for callers that ask for it.

### 8. Speculative verify

With speculative decoding, one forward produces several rows per request: the draft tree. `VerifyRows` (`verify_rows.py`) describes the layout (`tree` or `block`, `width()`), `VerifyStep` (`sampling_pipeline.py`, line 192) binds the batch and rows, and `VerifyAccept` / `TreeAccept` / `BlockAccept` (`verify_accept.py`) decide which draft tokens are accepted and which token is sampled at the first rejection. The grammar and penalties must be applied per path, with rollback when a branch is rejected, which is why `rollback(k)` exists on grammars.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `SamplingParams` | `sampling_params.py` | `max_new_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, penalties, `stop_token_ids`, `stop_strs`, `json_schema`, `regex`, `ebnf`, `structural_tag`, `logit_bias`, `n`, `beam_width`, seeds. |
| `SamplingBatchInfo` | `sampling_batch_info.py` | Per-row `temperatures`, `top_ps`, `top_ks`, `min_ps`, `penalties`, `grammars`, `facts`, `request_filtered_rows`. |
| `SamplingParamsPool` / `SamplingParamsTable` | `sampling_params_pool.py` | Row slots and gathered tensors. |
| `PenaltyTables` / `PenaltyRows` | `penalties.py` | `frequency`, `presence`, `repetition`, `min_new_tokens` tables and the gathered row view. |
| `BaseGrammarObject` | `base_grammar_backend.py` | FSM state, vocab mask fill, `accept_token`, `rollback`, `finished`. |
| `GrammarMask` | `base_grammar_backend.py` | Vocab mask tensor plus `apply(logits)`. |
| `SamplingPipeline` | `sampling_pipeline.py` | `sampler`, `watermark`. |
| `VerifyRows` / `VerifyAccept` | `verify_rows.py`, `verify_accept.py` | Row width, tree or block layout, accepted tokens and mask. |

## Pseudocode

The pipeline, simplified from `sample`:

```python
def sample(logits_output, forward_batch, observer=None, graph_token_ids=None):
    logits = logits_output.next_token_logits
    info = forward_batch.sampling_info
    check_no_nan(logits)

    penalties.apply(logits)          # repetition, frequency, presence, min_new_tokens
    observer.before_grammar(logits)  # optional hook
    apply_grammar_mask(logits, info)
    apply_logit_bias(logits, info)

    logprob_logits = watermark.apply(logits) if watermark else None
    ids = graph_token_ids
    if ids is None:
        apply_custom_logit_processor(logits, info)
        sanitize(logits)
        ids = sampler(logits, info, return_logprob, top_logprobs, seed_positions)
    penalties.commit(ids)
    watermark.commit(ids)
    return ids
```

Grammar compilation, simplified:

```python
def process_req_with_grammar(req):
    grammar = grammar_backend.get_cached_or_future_value((key_type, key_string))
    if isinstance(grammar, Future):
        grammar_queue.append(req)        # parked, not in waiting_queue
        req.grammar_future = grammar
        return False
    req.grammar = grammar
    return True

def get_ready_grammar_requests():
    ready = [r for r in grammar_queue if r.grammar_future.done()]
    for r in ready:
        r.grammar = resolve(r.grammar_future)   # or InvalidGrammarObject
    return ready
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `temperature`, `top_p`, `top_k`, `min_p` | `SamplingParams`, `SamplingBatchInfo` | Truncation and scaling. |
| `frequency_penalty`, `presence_penalty`, `repetition_penalty`, `min_new_tokens` | `PenaltyRows` | Logit edits from history. |
| `logit_bias` | `LogitBiasStore` | Per-token additive bias. |
| `json_schema`, `regex`, `ebnf`, `structural_tag` | `GrammarManager` | Constrained decoding. |
| `--grammar-backend` (`xgrammar`, `llguidance`, `outlines`, `none`) | `create_grammar_backend` | Which compiler. |
| `--grammar-cache-limit-bytes` | `BaseGrammarBackend` | Compiled grammar cache size. |
| `--enable-strict-thinking` | `GrammarManager`, `SamplingParams.normalize` | Allow reasoning-aware grammars. |
| `seed` | `Sampler` | Deterministic sampling per row. |
| `max_new_tokens`, `stop_token_ids` | scheduler finish checks | When to stop. |
| `--sampling-backend` / deterministic flags | `Sampler` | Kernel choice and determinism. |

## How it connects

- **← From §05:** the model runner produces the logits this pipeline consumes.
- **← From §02:** `SamplingParams` was normalized against the tokenizer there.
- **← From §03:** the scheduler calls the sampler after the forward, and `GrammarManager` is a scheduler component.
- **← From §13:** tool-call parsers and reasoning parsers choose grammars and structural tags and consume the output.
- **→ To §09:** verify acceptance uses the rows and masks described here.
- **→ To §14:** sampling parameters and grammar cache metrics are observable.

## Not confirmed

- The exact kernel used for the final draw depends on the backend and flags; I read the `Sampler` interface and the pipeline, not every kernel variant.
- The watermark engine's algorithm is only named; I did not dig into `watermarking/`.
- The XGrammar thinking-mode details are summarized from the class structure, not traced through every branch.
- The set of custom logit processors grows; the list above is what the module contains at this commit.
