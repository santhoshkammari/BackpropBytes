# 10. Decoding strategies, logits processors and continuous batching

> Scope: `src/transformers/generation/logits_process.py`, `stopping_criteria.py`, `candidate_generator.py`, `streamers.py`, `watermarking.py`, and every file under `generation/continuous_batching/`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    G["generate() in generation/utils.py"] --> LP["LogitsProcessorList"]
    G --> SC["StoppingCriteriaList"]
    G --> ST["BaseStreamer.put()"]
    G --> CG["CandidateGenerator"]
    LP --> SM["sample or beam pick"]
    SC --> DONE["unfinished_sequences == 0"]
    CG --> AD["_assisted_decoding"]
    AD --> SS["_speculative_sampling"]
    CB["ContinuousBatchingManager"] --> SCH["Scheduler"]
    CB --> CAC["PagedAttentionCache"]
    CB --> MR["ModelRunner"]
    MR --> CBLP["ContinuousBatchingLogitsProcessorList"]
    SCH --> REQ["RequestState"]
    CAC --> REQ
    REQ --> OUT["GenerationOutput"]
```

This section explains two ways to decode tokens. The first is the classic `generate()` loop. It runs one fixed batch, filters logits, and stops on criteria. The second is the continuous batching engine. It takes a stream of requests, schedules them each step, and keeps a paged KV cache. Both share the same logits processors. The first half of this section covers the shared pieces. The second half covers the queue-based engine.

## What this part does

Decoding is the step that turns model scores into text. At each step the model emits a vector of scores. One score per vocabulary token. The decoding code decides which token to keep. It also decides when to stop, what to show the user, and how to batch many users together.

The entry points are:

- `GenerationMixin.generate()` in `generation/utils.py`. It builds the processors and criteria, picks a mode, and calls `_sample`, `_beam_search` or `_assisted_decoding`.
- `LogitsProcessorList` and `StoppingCriteriaList` in `generation/logits_process.py` and `generation/stopping_criteria.py`. They are the shared filters.
- `ContinuousMixin.generate_batch()` and `ContinuousMixin.init_continuous_batching()` in `continuous_batching/continuous_api.py`. They are the request-queue entry points.

What goes in: token ids, a `GenerationConfig`, and optionally a `ContinuousBatchingConfig`. What comes out: generated token ids (classic path) or `GenerationOutput` objects (continuous batching path).

## File map

| path | what it does |
| --- | --- |
| `generation/logits_process.py` | `LogitsProcessor`, `LogitsProcessorList`, all warpers and processors, and the two watermark processors. |
| `generation/stopping_criteria.py` | `StoppingCriteria`, `StoppingCriteriaList`, `validate_stopping_criteria`, and the concrete criteria. |
| `generation/candidate_generator.py` | `CandidateGenerator` plus the assisted, prompt-lookup, early-exit, speculative, multi-token, MTP and DFlash generators. |
| `generation/streamers.py` | `BaseStreamer`, `TextStreamer`, `TextIteratorStreamer`, `AsyncTextIteratorStreamer`, `TextDiffusionStreamer`. |
| `generation/watermarking.py` | `WatermarkDetector`, `WatermarkDetectorOutput`, `BayesianDetectorConfig`, `BayesianDetectorModel`, `SynthIDTextWatermarkDetector`. |
| `continuous_batching/__init__.py` | Public re-exports: `ContinuousBatchingManager`, `ContinuousMixin`, `PagedAttentionCache`, `Scheduler`, `FIFOScheduler`, `PrefillFirstScheduler`, `RequestState`, `RequestStatus`. |
| `continuous_batching/requests.py` | `RequestStatus`, `RequestState`, `GenerationOutput`, `FutureRequestState`, `ScheduledBatch`. |
| `continuous_batching/scheduler.py` | `Scheduler`, `FIFOScheduler`, `PrefillFirstScheduler`. It decides what runs next. |
| `continuous_batching/cache.py` | `PagedAttentionCache`, `HookedDummyCache`, `group_layers_by_attn_type`, `hook_cached_tensor_meta`. |
| `continuous_batching/cache_allocators/` | `CacheAllocator`, `BlockLedger`, `CachePool`, `FullAttentionCacheAllocator`, `SlidingAttentionCacheAllocator`, `MLACacheAllocator`. |
| `continuous_batching/model_runner.py` | `ModelRunner`. It runs the forward pass and the sampling for one scheduled batch. |
| `continuous_batching/continuous_api.py` | `ContinuousBatchProcessor`, `ContinuousBatchingManager`, `ContinuousMixin`, `OutputRouter`, `BackgroundThreadStatus`. |
| `continuous_batching/input_outputs.py` | `PagedAttentionArgs`, `ContinuousBatchingIOs`, `ContinuousBatchingAsyncIOs`, `HostDeviceIOPair`. |
| `continuous_batching/cb_logits_processors.py` | `ContinuousBatchingLogitsProcessor`, `ContinuousBatchingLogitsProcessorList`, `CLASSIC_TO_CB_PROCESSORS_MAP`. |
| `continuous_batching/offloading_manager.py` | `OffloadingManager`. It moves KV blocks to CPU or resets them under memory pressure. |
| `continuous_batching/initialization.py` | `resolve_continuous_batching_config`. It fills defaults in `ContinuousBatchingConfig`. |
| `continuous_batching/distributed.py` | `DistributedHelper` and the tensor-parallel helpers. |
| `continuous_batching/utils.py` | `WorkloadHints`, `CudaGraphBuffer`, `build_attention_mask`, `pad_to_pow2`, `pad_to_pow4`, `drain_queue`. |

## How it works, step by step

### The logits processor contract

Every processor subclasses `LogitsProcessor` from `logits_process.py`. The contract is one method:

```python
def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor
```

`input_ids` is the sequence so far, shape `(batch_size, sequence_length)`. `scores` holds the prediction scores, shape `(batch_size, vocab_size)`. The method returns a tensor of the same shape. It can mask tokens (set them to `-inf`), scale them, or reorder them.

`LogitsProcessor` also declares one class attribute, `supports_continuous_batching: bool | None = None`. `True` means the continuous batching engine can run it. `False` means it cannot. `None` means it is not yet known. In this commit only `TemperatureLogitsWarper`, `TopKLogitsWarper` and `TopPLogitsWarper` set it to `True`. `MinLengthLogitsProcessor`, `MinNewTokensLengthLogitsProcessor`, `RepetitionPenaltyLogitsProcessor` and `EncoderRepetitionPenaltyLogitsProcessor` set it to `False`.

`LogitsProcessorList` is a subclass of `list`. Its `__call__` walks the list in order. For each processor it reads `inspect.signature(processor.__call__).parameters`. If the signature has more than two parameters, it forwards the extra keyword arguments from `kwargs`. If any required extra argument is missing, it raises `ValueError`. Otherwise it calls `processor(input_ids, scores)`. Chaining is therefore just function composition on `scores`, in list order.

The list is built by `GenerationMixin._get_logits_processor()` in `generation/utils.py`. It reads `GenerationConfig` fields such as `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `no_repeat_ngram_size`, `guidance_scale`, `forced_bos_token_id`, and `begin_suppress_tokens`. It appends a processor only when the matching field is set.

### The processors, grouped

All classes below are in `generation/logits_process.py`.

**Temperature.** `TemperatureLogitsWarper` divides the scores by `temperature`. Lower temperature sharpens the distribution. It does nothing when `temperature == 1`.

**Top-k.** `TopKLogitsWarper` keeps the `k` highest scores and sets the rest to `filter_value` (default `-inf`). It always keeps at least one token.

**Top-p (nucleus).** `TopPLogitsWarper` sorts tokens by probability and keeps the smallest prefix whose cumulative probability reaches `top_p`. It keeps at least `min_tokens_to_keep` tokens.

**Min-p.** `MinPLogitsWarper` keeps tokens whose probability is at least `min_p` times the maximum probability. So the cutoff is `min_p * max_prob`. A confident model filters harder.

**Top-h.** `TopHLogitsWarper` uses entropy. It takes the top `top_n` (default 100) tokens and computes their entropy `H(p)`. It keeps tokens in descending probability order while the cumulative entropy stays below `tau = H(p) * top_h`. It always keeps the first token.

**Typical.** `TypicalLogitsWarper` keeps tokens whose log probability is close to the entropy of the distribution, up to a probability `mass` (default 0.9). It can drop the most likely token.

**Epsilon.** `EpsilonLogitsWarper` keeps tokens with probability `>= epsilon`. It always keeps the `min_tokens_to_keep` highest tokens.

**Eta.** `EtaLogitsWarper` computes a dynamic cutoff `eta = min(epsilon, sqrt(epsilon * e^-entropy))` and drops tokens below it. It also keeps a minimum number of tokens.

**Repetition penalty.** `RepetitionPenaltyLogitsProcessor` rescales scores of tokens that already appear in the sequence. Positive scores are divided by the penalty, negative scores are multiplied by it. `EncoderRepetitionPenaltyLogitsProcessor` does the same for encoder input ids.

**No-repeat n-gram.** `NoRepeatNGramLogitsProcessor` bans a token if adding it would repeat an n-gram already seen. `EncoderNoRepeatNGramLogitsProcessor` applies the same rule using the encoder input.

**Bad words and sequence bias.** `SequenceBiasLogitsProcessor` adds a bias to chosen token sequences. `NoBadWordsLogitsProcessor` subclasses it and forces banned token sequences to `-inf`.

**Length and forced tokens.** `MinLengthLogitsProcessor` bans EOS before `min_length`. `MinNewTokensLengthLogitsProcessor` does the same relative to the prompt length. `ForcedBOSTokenLogitsProcessor` keeps only BOS on the first step. `ForcedEOSTokenLogitsProcessor` forces EOS at the last step. `ExponentialDecayLengthPenalty` raises the EOS score exponentially after `start_index`, so sequences end more naturally than at a hard cutoff.

**Prefix constraints.** `PrefixConstrainedLogitsProcessor` calls a user function `prefix_allowed_tokens_fn` and keeps only the allowed tokens for each row.

**Guidance (CFG).** `ClassifierFreeGuidanceLogitsProcessor` combines conditional and unconditional scores as `uncond + scale * (cond - uncond)`. `UnbatchedClassifierFreeGuidanceLogitsProcessor` does the same while running the unconditional model itself. `DiaClassifierFreeGuidanceLogitsProcessor` is a Dia-specific variant.

**Other.** `LogitNormalization` subtracts the log-sum-exp so scores become log probabilities. `InfNanRemoveLogitsProcessor` replaces NaN and infinite scores. `SuppressTokensLogitsProcessor` and `SuppressTokensAtBeginLogitsProcessor` ban token ids, always or on the first step. `WhisperTimeStampLogitsProcessor`, `WhisperNoSpeechDetection`, `AlternatingCodebooksLogitsProcessor`, `BarkEosPrioritizerLogitsProcessor`, `DiaEOSChannelFilterLogitsProcessor` and `DiaEOSDelayPatternLogitsProcessor` are model-specific.

**Watermark.** `WatermarkLogitsProcessor` and `SynthIDTextWatermarkLogitsProcessor` are described below.

### Stopping criteria

`StoppingCriteria` in `stopping_criteria.py` is an abstract class with the same call shape as a processor:

```python
def __call__(self, input_ids, scores, **kwargs) -> torch.BoolTensor
```

It returns one boolean per batch row. `True` means that row is done.

`StoppingCriteriaList` is a list subclass. Its `__call__` starts with all-`False` and ORs each criterion's result. So a row stops when any criterion says stop. Its `max_length` property returns the `max_length` of the first `MaxLengthCriteria` in the list, or `None`.

`validate_stopping_criteria(stopping_criteria, max_length)` copies the list. If it holds a `MaxLengthCriteria` with a different length, it warns. If it holds none, it appends `MaxLengthCriteria(max_length=max_length)`. So a maximum length is always enforced.

The concrete criteria are:

- `MaxLengthCriteria(max_length, max_position_embeddings)` stops when `input_ids.shape[1] >= max_length`. It only warns when the model's maximum length is exceeded.
- `MaxTimeCriteria(max_time, initial_timestamp)` stops when `time.time() - initial_timestamp > max_time`.
- `StopStringCriteria(stop_strings, tokenizer)` stops when a token completes a stop string. It precomputes, per token, which stop-string prefixes can end inside it. It then matches backwards with pure tensor operations, so it compiles with Torch or XLA. It caches tokenizer embeddings in the module-level `STOP_STRING_EMBEDDING_CACHE`.
- `EosTokenCriteria(eos_token_id)` stops when the last new token is in `eos_token_id`.
- `ConfidenceCriteria(assistant_confidence_threshold)` stops when the assistant's probability for the last token is below the threshold. It is used to end speculative drafting early.

In `_sample` and `_beam_search`, the loop calls `stopping_criteria(input_ids, scores)` after each step. Rows that return `True` are removed from `unfinished_sequences`. The loop ends when `unfinished_sequences.max() == 0`.

### Candidate generators and assisted decoding

Assisted decoding uses a small draft model or a cheap heuristic to propose several tokens. The target model then checks them in one forward pass.

`CandidateGenerator` in `candidate_generator.py` is the base class. A subclass implements:

- `get_candidates(input_ids, **kwargs) -> (candidate_input_ids, candidate_logits)`. `candidate_logits` may be `None`.
- `update_candidate_strategy(input_ids, scores, num_matches)`. It adjusts how many tokens to draft next time.

The class attribute `requires_model_outputs` says if it needs model outputs.

The subclasses at this commit are:

- `AssistedCandidateGenerator` - drafts with a separate assistant model.
- `AssistedCandidateGeneratorDifferentTokenizers` - the assistant and target use different tokenizers.
- `UniversalSpeculativeDecodingGenerator` - a speculative variant built on the different-tokenizer class.
- `PromptLookupCandidateGenerator` - finds the last n-gram of the prompt in the input and copies the tokens that followed it. It returns `(candidate_input_ids, None)`.
- `EarlyExitCandidateGenerator` - drafts by exiting the target model at an early layer.
- `SinglePositionMultiTokenCandidateGenerator` - a Gemma4 assistant that proposes many tokens from one position.
- `MTPCandidateGenerator` - multi-token prediction heads.
- `DFlashTokenCandidateGenerator` - the DFlash speculation path.

`GenerationMixin._get_candidate_generator()` in `generation/utils.py` selects one. It checks `assistant_early_exit`, `prompt_lookup_num_tokens`, `use_mtp`, the Gemma4 assistant, and `speculation_type == "dflash"`. If none is set, it returns `AssistedCandidateGenerator` or `UniversalSpeculativeDecodingGenerator`.

`_assisted_decoding()` does the verification. It requires `batch_size == 1` and a croppable cache. It gets candidates, runs the target model on all of them, then compares.

- With `do_sample` and candidate logits, it calls `_speculative_sampling()` (algorithm 1 of paper 2211.17192). The assistant distribution is `q`, the target is `p`. Each candidate token is accepted with probability `min(1, p/q)`. On the first rejection it samples from the residual `max(0, p - q)`.
- Otherwise it does a prefix match against the target's greedy pick or multinomial pick.

Then it crops the cache by `candidate_length - n_matches`. `update_candidate_strategy()` sees `n_matches` and adjusts the draft length.

There is no EAGLE generator at this commit. A search for `Eagle` or `eagle` under `generation/` returns no matches.

### Streamers

`BaseStreamer` in `streamers.py` has two methods: `put(value)` for new tokens and `end()` for the end. `TextStreamer` adds the `on_finalized_text(text, stream_end)` hook.

`TextStreamer` decodes tokens as they arrive. It keeps a `token_cache` so it never prints a partial multi-token character. When the decoded tail may be an incomplete character (`\ufffd`), or contains only letters, marks, numbers or spaces, it holds the last token back. It also keeps `print_len` so it prints only the new text.

`TextIteratorStreamer` subclasses it. It puts decoded text into a `queue.Queue` instead of printing. The caller runs generation in a background thread and reads the queue in the main thread. This is how web UIs and Gradio apps stream output. A `timeout` lets a reader give up on an empty queue. `skip_prompt` and `skip_special_tokens` control what reaches the queue.

`AsyncTextIteratorStreamer` does the same with `asyncio.Queue` for async servers. `TextDiffusionStreamer` handles diffusion models, where tokens are not produced left to right.

The streamer is called inside the decoding loop. In `_sample`, the loop calls `StopCheck.__call__(unfinished_sequences, tokens, length)`, and that calls `self.streamer.put(tokens.cpu())`. `DeferredStopCheck` is a subclass used when the device is the bottleneck: on `mps`, or on `cuda` with `torch.compile`. If the user asks for the cache back, `is_supported()` also requires `cache.is_croppable`. It streams one step late to avoid a host-device sync. Its `finish()` returns the number of steps to undo, and `_undo_generation_steps()` removes them from the returned sequences.

### Watermarking

Watermarking changes the logits in a secret, detectable way.

`WatermarkLogitsProcessor` (in `logits_process.py`) hashes the last `context_width` tokens with a fixed random table and a `hashing_key`. The hash seeds a `torch.Generator`, which permutes the vocabulary. The first `greenlist_ratio` (default 0.25) of the permutation is the green list. The processor then adds `bias` (default 2.0) to the green-list scores. With `seeding_scheme="selfhash"` it first runs a short rejection-sampling loop over the top candidate tokens. With `"lefthash"` it seeds on the last token alone. A detector that knows the key can test whether generated text favors the green list.

`SynthIDTextWatermarkLogitsProcessor` implements Google DeepMind's SynthID-Text. It hashes n-grams of the context (`ngram_len`, `keys`, `sampling_table_size`, `sampling_table_seed`, `context_history_size`) into g values, taken from a precomputed random sampling table. `update_scores()` reweights the probabilities at each depth with `probs * (1 + g - g_mass)`. A `SynthIDTextWatermarkState` object carries the running context, the context history, and `num_calls`. Repeated contexts are skipped.

`watermarking.py` holds the detectors. `WatermarkDetector` scores text with the green-list test and returns `WatermarkDetectorOutput`. That output holds `num_tokens_scored`, `num_green_tokens`, `green_fraction`, `z_score`, `p_value`, `prediction`, and `confidence`. `BayesianDetectorConfig` and `BayesianDetectorModel` (with `BayesianDetectorWatermarkedLikelihood` and `BayesianWatermarkDetectorModelOutput`) are a separate learned detector. `SynthIDTextWatermarkDetector` is the matching detector for SynthID text.

### Continuous batching

Continuous batching serves many requests at once. A normal `generate()` call has a fixed batch. If one sequence finishes early, its slot is wasted until the slowest sequence ends. Continuous batching fills each slot again as soon as a request finishes, at every decoding step.

The engine has these layers:

**Manager.** `ContinuousBatchingManager` in `continuous_api.py` owns two queues: `input_queue` (new `RequestState` objects, `maxsize=max_queue_size`) and `cancel_queue` (request ids to cancel). It runs a background thread. `_generation_loop_body()` calls the processor, and `_generation_step()` runs the model. Public methods include `add_request()`, `add_requests()`, `cancel_request()`, `get_result()`, `register_result_handler()`, `pause()`, `reset_prefix_cache()`, and `__iter__()`.

**Processor.** `ContinuousBatchProcessor` holds the loop state. `prepare_next_batch()` asks the scheduler for work and builds tensors. `update_batch()` reads outputs, checks stop conditions, and frees finished requests.

**Scheduler.** `Scheduler` in `scheduler.py` keeps `waiting_requests` and `active_requests`. `schedule_batch(token_budget, cache_budget)` returns a `ScheduledBatch` or `None`. `FIFOScheduler` takes the oldest requests first. `PrefillFirstScheduler` prefers prefill work before decode work. A safety margin (`0.15` for FIFO by default, `0.0` for PrefillFirst) reserves cache headroom. `_try_to_meet_safety_margin()` frees sectors and evicts cached blocks when the budget is tight.

**Requests.** `RequestState` in `requests.py` carries the prompt tokens (`initial_tokens`), the generated tokens, the `position_offset`, the number of allocated blocks, and a `RequestStatus`. The status enum is `PENDING = 0`, `PREFILLING = 1`, `DECODING = 2`, `FINISHED = 3`, `FAILED = 4`. `GenerationOutput` is the result the user receives. `FutureRequestState` wraps a request with what the next step needs: `has_new_token`, `complete_blocks`, and `query_length`. `ScheduledBatch` is the list of them for one step, plus `num_q_tokens` and `use_block_table`.

**Cache.** `PagedAttentionCache` in `cache.py` stores keys and values in fixed-size pages. The hierarchy is page (one layer of one sequence), block (one request, one page per layer), and sector (one attention type). `bytes_per_sector` is the least common multiple of every allocator's bytes per block and 128. It keeps two "trash" sectors that are never allocated, for padding. `CacheAllocator` per attention type (full, sliding, MLA) tracks blocks in a `BlockLedger`, which holds shared reference counts, content hashes for prefix sharing, and unreferenced blocks kept for reuse. `allow_block_sharing` (default `True`) enables prefix sharing.

**Model runner.** `ModelRunner` in `model_runner.py` runs the forward pass for one `ScheduledBatch`. It builds `PagedAttentionArgs`, calls the model, applies the logits processors, and samples. It also does `warmup()` and probe sizing so that compile shapes are known.

**Inputs and outputs.** `ContinuousBatchingIOs` in `input_outputs.py` owns the static device tensors. `prepare_batch_tensors()` resets them and fills `input_ids`, `position_ids`, `cu_seq_lens_q`, `cu_seq_lens_k`, and the attention mask from the scheduled requests. `PagedAttentionArgs` is the typed dict of forward kwargs. `HostDeviceIOPair` and `ContinuousBatchingAsyncIOs` handle async copies.

**Logits processors.** `cb_logits_processors.py` re-implements the shared filters for batched requests. `ContinuousBatchingLogitsProcessor` declares which kwargs it needs. `ContinuousBatchingLogitsProcessorList` applies them per request. `CLASSIC_TO_CB_PROCESSORS_MAP` maps a classic processor class to its continuous batching version. With `drop_unsupported_processors=True`, unsupported classic processors are dropped instead of raising.

**Offloading.** `OffloadingManager` in `offloading_manager.py` acts when the GPU cache is full. It either copies KV blocks into a pinned CPU buffer (CPU offload) or throws the cache away and re-prefills later (soft reset). `offload_requests()` does the work. `restore_scheduled_requests()` brings requests back.

**Initialization.** `resolve_continuous_batching_config()` in `initialization.py` turns a partly set `ContinuousBatchingConfig` into a full one. It computes `num_blocks`, `num_sectors`, and padding bounds from the model config and the device memory.

**Distributed.** `distributed.py` provides `DistributedHelper` for tensor parallel ranks, with a process group and timeouts.

**Utilities.** `utils.py` has `WorkloadHints` (average prompt and output length), `CudaGraphBuffer` (captured CUDA graphs by shape key), `build_attention_mask`, and padding helpers `pad_to_pow2` and `pad_to_pow4`.

### Request lifecycle

```mermaid
flowchart LR
    A["add_request -> input_queue"] --> B["waiting_requests"]
    B --> C["Scheduler.schedule_batch"]
    C --> D["prefill: PREFILLING"]
    D --> E["decode step: DECODING"]
    E --> F{"stop criteria or EOS"}
    F -- "no" --> E
    F -- "yes" --> G["FINISHED -> OutputRouter"]
    E --> H{"cache budget tight"}
    H -- "yes" --> I["OffloadingManager.offload_requests"]
    I --> B
    E --> J{"user cancel"}
    J -- "yes" --> K["FAILED or cancelled"]
```

One request does the following. The user calls `add_request()`, and a `RequestState` enters `input_queue`. The processor drains the queue into the scheduler's `waiting_requests`. `schedule_batch()` picks requests that fit the token and cache budgets. The request is prefilled over its prompt and moves to `DECODING`. Each step produces one token per active request. The stop check reads EOS, max length, and per-request criteria. A finished request moves to `FINISHED`, its cache blocks are freed, and `OutputRouter` delivers a `GenerationOutput`. If the cache is full, `OffloadingManager` moves blocks aside so other requests can run.

### How continuous batching differs from `generate()`

| aspect | `generate()` | continuous batching |
| --- | --- | --- |
| Input | one fixed batch of prompts | an open queue of requests |
| Batching | fixed for the whole call | rebuilt every step |
| Cache | one contiguous `Cache` per sequence | paged sectors and blocks in `PagedAttentionCache` |
| Scheduling | none; all rows step together | `Scheduler.schedule_batch()` each step |
| Stopping | `StoppingCriteriaList` per row | per-request state plus `RequestStatus` |
| Output | one tensor | a stream of `GenerationOutput` |
| Long-lived | no | yes: the manager thread stays up between requests |

The classic path is a pure function of its inputs. The continuous path is a server: it owns memory, a thread, and a queue, and it keeps running.

Which pieces go where:

- **Used by both:** the `LogitsProcessor` contract. Continuous batching reuses the classic warpers through `CLASSIC_TO_CB_PROCESSORS_MAP` (temperature, top-k, top-p), and the model forward pass.
- **Used only by `generate()`:** `StoppingCriteriaList` and its criteria, the `CandidateGenerator` family, `BaseStreamer` and its subclasses, and the watermark processors.
- **Used only by continuous batching:** `Scheduler`, `PagedAttentionCache`, `BlockLedger`, `OffloadingManager`, `ModelRunner`, `ContinuousBatchingIOs`, `ContinuousBatchingLogitsProcessorList`, `OutputRouter`, and `RequestState`/`RequestStatus`. Requests set `streaming: bool`, and results come back as `GenerationOutput` objects, not through a `BaseStreamer`.

## Key data structures

| class | main fields | meaning |
| --- | --- | --- |
| `LogitsProcessor` | `supports_continuous_batching: bool \| None` | one filter over `scores` |
| `LogitsProcessorList` | inherits `list` | ordered chain of processors |
| `StoppingCriteria` | `__call__(input_ids, scores, **kwargs)` | one boolean per row |
| `StoppingCriteriaList` | inherits `list`, `max_length` property | OR of all criteria |
| `MaxLengthCriteria` | `max_length`, `max_position_embeddings` | length stop |
| `StopStringCriteria` | `stop_strings`, `tokenizer`, `eos_token_id` | string match stop |
| `CandidateGenerator` | `requires_model_outputs` | drafts tokens |
| `BaseStreamer` | `put`, `end` | receives new tokens |
| `TextStreamer` | `tokenizer`, `token_cache`, `print_len` | prints decoded text |
| `TextIteratorStreamer` | `text_queue`, `timeout` | puts text in a queue |
| `RequestStatus` | `PENDING`, `PREFILLING`, `DECODING`, `FINISHED`, `FAILED` | request state enum |
| `RequestState` | `initial_tokens`, `generated_tokens`, `position_offset`, `allocated_blocks`, `max_new_tokens`, `eos_token_id`, `_status` | one live request |
| `GenerationOutput` | `request_id`, `prompt_ids`, `generated_tokens`, `logprobs`, `error`, `status`, `created_time`, `lifespan` | one result |
| `ScheduledBatch` | list of `FutureRequestState` | work for one step |
| `PagedAttentionCache` | sectors, blocks, allocators | paged KV memory |
| `BlockLedger` | `shared_ref_counts`, `hash_to_block`, `block_to_hash` | block bookkeeping |
| `ModelRunner` | model, cache, io, processors | runs one batch |

## Pseudocode

Simplified sampling loop, from `GenerationMixin._sample()`:

```python
# simplified
input_ids = prompt
unfinished = ones(batch_size, dtype=bool)
while True:
    logits = model(input_ids, past_key_values=cache).logits[:, -1, :]
    scores = logits_processor(input_ids, logits)        # LogitsProcessorList
    next_tokens = multinomial(softmax(scores / temperature))  # or argmax
    input_ids = cat([input_ids, next_tokens[:, None]], dim=-1)
    if streamer is not None:
        streamer.put(next_tokens.cpu())
    if eos_token_id is not None:
        unfinished &= ~isin(next_tokens, eos_token_id)
    if stop_check(unfinished, next_tokens, length):     # StopCheck
        break
    if stopping_criteria(input_ids, scores).all():      # StoppingCriteriaList
        break
streamer.end()
```

Simplified assisted decoding, from `_assisted_decoding()` and `_speculative_sampling()`:

```python
# simplified
while True:
    candidates, candidate_logits = candidate_generator.get_candidates(input_ids)
    target_logits = target_model(candidates).logits
    if do_sample and candidate_logits is not None:
        new_tokens, n_matches = speculative_sampling(
            candidates, candidate_logits, n_candidates, target_logits
        )
    else:
        n_matches = prefix_match(candidates, argmax(target_logits))
        new_tokens = candidates[:, : n_matches + 1]
    input_ids = cat([input_ids, new_tokens], dim=-1)
    cache.crop(candidate_length - n_matches)
    candidate_generator.update_candidate_strategy(input_ids, target_logits, n_matches)
    if stopping_criteria(input_ids, None).all():
        break
```

Simplified continuous batching step, from `ContinuousBatchingManager._generation_loop_body()` and `ContinuousBatchProcessor`:

```python
# simplified
while manager_running:
    drain(input_queue into scheduler.waiting_requests)
    batch = scheduler.schedule_batch(token_budget, cache_budget)
    if batch is None:
        offloading_manager.offload_requests()   # CPU swap or soft reset
        continue
    io.prepare_batch_tensors(batch, cb_logits_processors)
    logits = model_runner.compute_batch(batch)  # forward + processors + sample
    io.prepare_batch_update()
    for request in batch.requests:
        request.append(new_token)
        if request.is_done():
            scheduler.finish_request(request.id)
            cache.free(request)
            output_router.deliver(request.output())
```

## Knobs

| setting | default | where it is read |
| --- | --- | --- |
| `temperature`, `top_k`, `top_p`, `min_p`, `top_h`, `typical_p`, `epsilon_cutoff`, `eta_cutoff` | unset | `_get_logits_processor()` builds warpers |
| `repetition_penalty`, `no_repeat_ngram_size` | unset | `_get_logits_processor()` |
| `guidance_scale` | unset | `_get_logits_processor()` adds CFG |
| `max_length`, `max_new_tokens` | from config | `generate()`, then `validate_stopping_criteria()` |
| `eos_token_id`, `stop_strings` | from config | `_get_stopping_criteria()` |
| `assistant_model`, `assistant_early_exit`, `prompt_lookup_num_tokens`, `speculation_type` | unset | `_get_candidate_generator()` |
| `skip_prompt`, `skip_special_tokens` | `False` / `False` | `TextIteratorStreamer` |
| `page_size` | `256` | `ContinuousBatchingConfig` (L1805) |
| `num_blocks`, `num_sectors` | `None` (computed) | `ContinuousBatchingConfig` |
| `max_batch_tokens` | set by config | `ContinuousBatchingConfig` |
| `max_requests_per_batch` | set by config | `Scheduler.__init__` |
| `max_blocks_per_request` | set by config | `ContinuousBatchingConfig` |
| `allow_block_sharing` | `True` | `PagedAttentionCache` |
| `use_async_batching`, `use_cuda_graph` | from config | `ContinuousBatchingIOs`, `ModelRunner` |
| `q_padding_lower_bound` | `64` | `ContinuousBatchingConfig` |
| `kv_padding_lower_bound` | `1024` | `ContinuousBatchingConfig` |
| `scheduler_type` | `"fifo"` | maps to `FIFOScheduler` via `SCHEDULER_MAPPING` |
| `safety_margin` | `0.15` FIFO / `0.0` PrefillFirst | `Scheduler.__init__` |
| `return_logprobs` | `False` | `GenerationOutput.logprobs` |
| `seed` | `None` | sampling in `ModelRunner` |
| `auto_switch_to_flash` | `True` | initialization |
| `cpu_offload_space` | `0.0` | `OffloadingManager` |
| `cpu_offload_space_safety_threshold` | `0.8` | `OffloadingManager._compute_num_cpu_sectors()` |
| `max_queue_size` | `0` (unbounded) | `input_queue` size |
| `per_request_processors` | `False` | `ContinuousBatchingLogitsProcessorList` |
| `drop_unsupported_processors` | `True` | `cb_logits_processors.py` |
| `disable_nccl_graph_mixing` | `True` | distributed init |
| `cpu_group_timeout` | `300.0` | `distributed.py` |

A few environment variables matter. `distributed.py` (L181) reads `NCCL_GRAPH_MIXING_SUPPORT` to decide if NCCL graph mixing is safe. `configuration_utils.py` (L1917-L1923) reads `NCCL_GRAPH_MIXING_SUPPORT` and `WORLD_SIZE`, and it can set `NCCL_GRAPH_MIXING_SUPPORT=0`. `generation/utils.py` (L2528) sets `TOKENIZERS_PARALLELISM=0`. The accelerator module comes from `utils.get_available_accelerator_module()`.

## How it connects

This subsystem sits at the end of the pipeline, after the model forward pass.

It gets from the modeling core (§02, §03, §06) a `PreTrainedModel` whose forward returns logits. It gets from configuration (§01) the `GenerationConfig`, `GenerationMode`, `CompileConfig` and `ContinuousBatchingConfig` objects. It gets from attention and masks (§05) the cache objects and the `PagedAttentionArgs` mask shapes that `build_attention_mask()` fills. It gets from tokenizers (§07) the `PreTrainedTokenizerBase` that `StopStringCriteria` and `TextStreamer` need. The overall generation entry point is described in §09; this section goes deeper into the pieces under it.

It gives back token ids, text chunks and `GenerationOutput` objects. It also gives the model a place to run: `ModelRunner` calls the model, and `PagedAttentionCache` holds what the attention layers write. The `GenerationMixin` class in `generation/utils.py` inherits from `ContinuousMixin`, so `generate()` and `generate_batch()` live on the same model object.

## Not confirmed

- No EAGLE candidate generator exists at this commit. One may look for it, but a search for `Eagle` under `generation/` finds nothing, so its behavior here is (not confirmed).
- `PhrasalConstraint` does not exist at this commit. It is not in `stopping_criteria.py` or anywhere else in the source, so its current form is (not confirmed).
- Exact byte and memory numbers for `PagedAttentionCache` depend on the model and device. The code computes them at runtime, and I did not run it.
- The precise default values of some `ContinuousBatchingConfig` fields that are set from the model config or device memory. `resolve_continuous_batching_config()` computes them, and they are (not confirmed) without running on real hardware.
- How fast the assisted speculative path accepts tokens depends on the model pair. The code path is confirmed, but acceptance rates are not.
