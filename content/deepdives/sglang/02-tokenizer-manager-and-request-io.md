# 02. Tokenizer manager and request IO

> Scope: `python/sglang/srt/managers/tokenizer_manager.py`, `detokenizer_manager.py`, `incremental_detokenize.py`, `io_struct.py`, `async_dynamic_batch_tokenizer.py`, `multimodal_processor.py`, `multi_tokenizer_mixin.py`. Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart LR
  A["HTTP route"] --> B["GenerateReqInput"]
  B --> C["normalize and validate"]
  C --> D["tokenize, load media, build grammar"]
  D --> E["TokenizedGenerateReqInput"]
  E -->|"PUSH"| F["Scheduler"]
  F -->|"BatchTokenIDOutput"| G["DetokenizerManager"]
  G --> H["BatchStrOutput"]
  H -->|"PUSH"| I["TokenizerManager.handle_loop"]
  I --> J["ReqState.out_list"]
  J --> K["JSON or SSE to the client"]
```

The tokenizer manager is the front desk. It accepts many request shapes, turns each into a clean tokenized object, remembers the state of every in-flight request, and turns raw token ids from the scheduler back into text.

## What this part does

- **In:** `GenerateReqInput` or `EmbeddingReqInput` objects from every API dialect, already parsed to JSON-like Python data.
- **Out:** `TokenizedGenerateReqInput` / `TokenizedEmbeddingReqInput` to the scheduler, and per-request output dicts to the HTTP layer.
- **Why it exists:** tokenization, detokenization, image and audio preprocessing and stop-string trimming are CPU-heavy and sometimes slow. Keeping them outside the scheduler process means the GPU loop never waits for a JPEG decode or a Hugging Face tokenizer call.

## File map

| Path | One line |
| - | - |
| `managers/tokenizer_manager.py` | `TokenizerManager` (5,900+ lines): validation, tokenization, dispatch, response assembly, abort, pause, LoRA resolution, weight-update control. |
| `managers/io_struct.py` | Every IPC message type: `GenerateReqInput`, `TokenizedGenerateReqInput`, `BatchTokenIDOutput`, `BatchStrOutput`, `AbortReq`, weight and cache control structs, msgpack helpers. |
| `managers/detokenizer_manager.py` | `DetokenizerManager`: receives token ids, emits text. |
| `managers/incremental_detokenize.py` | `DetokenizeState`, `DetokenizeStateTable`, `DetokenizeHeader`: per-request incremental decode state. |
| `managers/async_dynamic_batch_tokenizer.py` | Batches many async tokenize calls into one tokenizer call. |
| `managers/multimodal_processor.py` | Wraps the model's multimodal processor for the tokenizer process. |
| `managers/multi_tokenizer_mixin.py` | Routing when `--tokenizer-worker-num > 1`. |
| `managers/tokenizer_manager_score_mixin.py` | `/v1/score` style requests. |

## How it works, step by step

### 1. Accept and normalize

`TokenizerManager.generate_request` is the single door for generation and embedding requests. It does, in order:

1. `obj.normalize_batch_and_arguments()`. `GenerateReqInput` is a flexible shape: one prompt or a list, text or token ids or embeddings, one image or a list of lists. Normalization expands `n`, broadcasts scalar parameters to every item, and produces one uniform list. This is where `__getitem__` on the request object is used to split a batch.
2. Defaults and checks. `_set_default_priority` fills priority. `_validate_routed_dp_rank` checks a caller's pin. `max_thinking_tokens` without `--enable-strict-thinking` is rejected here.
3. `_init_req_state` creates one `ReqState` per rid and stores it in `rid_to_state`. A `rid` may be caller-supplied or generated.
4. Pause gate and elastic-shrink gate. A request waits while the engine is paused or while an elastic EP shrink is in progress.
5. LoRA resolution: `_validate_and_resolve_lora` checks the adapter name against the loaded adapters.

### 2. Tokenize one request

`_tokenize_one_request` is the big converter. It handles:

- text → ids with the Hugging Face tokenizer, batched through `_batch_tokenize_and_process` when several requests arrive together;
- raw ids or input embeddings (they pass through, with validation);
- multimodal inputs: `_prepare_mm_features_for_dispatch` calls the model's `MultimodalProcessorMixin` to load images, video or audio and produce pixel tensors plus the placeholder-expanded token ids;
- sampling parameters: `SamplingParams.normalize(tokenizer)` fills tokenizer-dependent fields such as stop strings and their max length;
- per-request flags such as `return_logprob`, `logprob_start_len`, `top_logprobs_num`, `stream`;
- input length checks against the model context window.

The result is a `TokenizedGenerateReqInput`, a `msgspec` struct that is cheap to serialize.

### 3. Send and remember

`_send_one_request` serializes the object with msgpack (`sock_send`) and pushes it on the ZMQ socket to the scheduler. Before that, `_mark_request_dispatched` marks the state, so an abort that races the send can be resolved correctly. After that, `_wait_one_response` waits on an `asyncio.Event` that the response path sets.

### 4. Receive outputs

`handle_loop` is a coroutine started on first use (`auto_create_handle_loop`). It blocks on `async_sock_recv(self.recv_from_detokenizer)` and dispatches by type:

- `BatchStrOutput`, `BatchTokenIDOutput`, `BatchEmbeddingOutput` → `_handle_batch_output`;
- control replies (weight update, LoRA, session, pause) → `_result_dispatcher`.

`_handle_batch_output` walks each row. For each rid it finds the `ReqState`, updates request statistics, builds the `meta_info` dict (finish reason, prompt tokens, weight version, retractions, scheduler timings, logprobs, cached tokens, reasoning tokens, completion tokens), appends the new text or ids, and sets the event when the request finished. Streaming clients receive the accumulated delta; non-streaming clients wait for the final row.

### 5. Detokenize

The scheduler sends `BatchTokenIDOutput` to the `DetokenizerManager`. Its `event_loop` receives rows and `handle_batch_token_id_out` decodes them. Incremental decode matters because tokenizers are not always prefix-stable: a byte pair token can change the text before it. `incremental_detokenize.py` keeps a `DetokenizeStateTable` with a bounded number of entries (`DETOKENIZER_MAX_STATES`), and decodes only the safe prefix, holding back a few tokens. Text is then checked against stop strings (`trim_matched_stop`) and the finished row is sent back as `BatchStrOutput`.

### 6. Backpressure and aborts

If the client disconnects, `_send_with_disconnect_monitor` cancels the wait and `abort_request` sends an `AbortReq` to the scheduler. `pending_aborts` covers the race where the abort arrives before the request was sent. `_release_unsent` drops states that never reached the scheduler, so `rid_to_state` cannot leak.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `GenerateReqInput` | `io_struct.py` | `rid`, `text`, `input_ids`, `input_embeds`, `image_data`, `video_data`, `audio_data`, `sampling_params`, `return_logprob`, `logprob_start_len`, `top_logprobs_num`, `stream`, `lora_path`, `session_id`, `priority`, `extra_key`, `cache_salt`. |
| `TokenizedGenerateReqInput` | `io_struct.py` | `input_ids`, `input_text`, `mm_inputs`, `sampling_params`, `return_logprob`, `stream`, `lora_id`, `session_id`, `bootstrap_host/port/room` (PD), `routed_dp_rank`, `priority`. |
| `ReqState` | `tokenizer_manager.py` | `out_list`, `finished`, `event`, `obj`, `time_stats`, `output_ids`, `text` and `text_chunks`, logprob lists, `dispatched`, `abort_sent`, `last_output_offset`. |
| `BatchTokenIDOutput` | `io_struct.py` | Per-row rids, token ids, finished reasons, logprobs, prompt/completion counts, scheduler time stats. |
| `BatchStrOutput` | `io_struct.py` | The same rows after detokenization: text instead of ids. |
| `BatchEmbeddingOutput` | `io_struct.py` | Embeddings and per-row metadata. |

## Pseudocode

The request path, simplified:

```python
async def generate_request(obj):
    obj.normalize_batch_and_arguments()
    states = init_req_state(obj)                  # rid -> ReqState

    for sub in obj:                              # one item of the normalized batch
        tok = await tokenize_one_request(sub)    # text, media, sampling params
        mark_dispatched(sub.rid)
        send(tok)                                # ZMQ PUSH to the scheduler

    async for row in wait_one_response(obj):      # woken by handle_loop
        if obj.stream:
            yield delta(row)                     # SSE chunk
        if row.finished:
            yield final(row)
            break
```

The incremental detokenizer, simplified:

```python
def decode_row(ids, state):
    text = state.prefix + tokenizer.decode(ids)
    safe, hold = split_at_stable_boundary(text)   # keep a few tokens back
    state.prefix = hold
    return safe
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--tokenizer-worker-num` | `multi_tokenizer_mixin.py`, HTTP launch | Several tokenizer processes share the socket. |
| `--skip-tokenizer-init` | `TokenizerManager.init_tokenizer` | Inputs must be token ids; the tokenizer is not loaded. |
| `--stream-interval` (`SamplingParams.stream_interval`) | `_stream_one_response` | Minimum number of tokens between streamed chunks. |
| `--enable-metrics` | `collect_metrics` | Emit tokenizer-side Prometheus metrics. |
| `--max-running-requests`, context length | `_validate_one_request` | Reject or truncate prompts that are too long. |
| `--tokenizer-path`, `--chat-template` | `init_tokenizer_and_processor` | Which tokenizer and template are used. |

## How it connects

- **← From §01:** the HTTP layer calls `generate_request` and consumes its async iterator.
- **→ To §03:** sends `TokenizedGenerateReqInput`; the scheduler answers with `BatchTokenIDOutput`.
- **← From §04:** the multimodal processor is built from the model config and the KV cache page size.
- **→ To §08:** `SamplingParams` is normalized here and used there.
- **→ To §13:** grammar and tool-parser choices are resolved here, then compiled by the scheduler's `GrammarManager`.

## Not confirmed

- The exact set of fields on `GenerateReqInput` grows every release; the table lists the important ones, not all.
- I did not measure the detokenizer's hold-back window; it is configured inside `incremental_detokenize.py` and I did not trace every branch.
