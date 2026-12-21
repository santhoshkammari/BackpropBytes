# 09. Sampling, structured output and speculative decoding

> Scope: `vllm/v1/worker/gpu/sample/` (all files), `vllm/v1/sample/ops/`, `vllm/v1/worker/cpu/sampler.py`, `vllm/sampling_params.py`, `vllm/logits_process.py`, `vllm/logprobs.py`, `vllm/v1/engine/logprobs.py`, `vllm/v1/structured_output/`, `vllm/v1/worker/gpu/structured_outputs.py`, `vllm/v1/worker/gpu/spec_decode/`, `vllm/v1/spec_decode/`, `vllm/config/speculative.py`, `vllm/v1/watermarking/`. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    accTitle: In one picture
    accDescr: Flowchart: SamplingParams (per request); Sampler.add_request(); Per-slot GPU tables: SamplingStates, LogitBiasState, PenaltiesState, BadWordsState; Scheduler.get_grammar_bitmask() ...
    SP["SamplingParams (per request)"] --> ADD["Sampler.add_request()"]
    ADD --> ST["Per-slot GPU tables: SamplingStates, LogitBiasState, PenaltiesState, BadWordsState"]
    SCH["Scheduler.get_grammar_bitmask() on CPU"] --> GO["GrammarOutput (bitmask rows)"]
    FWD["Target model forward"] --> HS["hidden_states"]
    HS --> LOG["compute logits"]
    LOG --> MASK["masked_token_ids set to -inf"]
    GO --> BM["StructuredOutputsWorker.apply_grammar_bitmask()"]
    MASK --> BM
    BM --> Q{"draft tokens in batch?"}
    Q -->|"no"| SAM["Sampler.__call__()"]
    Q -->|"yes"| RS["RejectionSampler.__call__()"]
    ST --> SAM
    ST --> RS
    SAM --> OUT["SamplerOutput: tokens, logprobs, num_sampled"]
    RS --> OUT
    OUT --> POST["postprocess_sampled(): update token history"]
    POST --> SPEC["speculator.propose(): next k draft tokens"]
    SPEC --> DTH["DraftTokensHandler to scheduler"]
```

The model gives one row of logits per position that must produce a token.
vLLM first removes forbidden tokens (fixed masks and the grammar bitmask).
Then the `Sampler` applies each request's own settings and picks one token per row with a seeded Gumbel-max draw.
With speculative decoding, a cheap drafter proposes k tokens. The target model scores all of them in one forward pass. The `RejectionSampler` keeps a prefix of the drafts and adds one more token.

## What this part does

This part turns logits into tokens. A logit is a raw score from the model for one vocabulary token. A higher logit means the token is more likely.

Inputs:
- A logits tensor `[num_logits_rows, vocab_size]` from the target model.
- An `InputBatch` (`vllm/v1/worker/gpu/input_batch.py`). It maps each logits row to a persistent request slot (`expanded_idx_mapping`) and gives positions and input token ids.
- Per-request settings from `SamplingParams` (`vllm/sampling_params.py`). They were copied into GPU tables when the request joined the batch.
- An optional grammar bitmask from the scheduler (`GrammarOutput`, `vllm/v1/core/sched/output.py`).
- Optional draft tokens and draft logits from the speculator.

Outputs:
- `SamplerOutput` (`vllm/v1/worker/gpu/sample/output.py`): sampled token ids, optional logprobs, `num_sampled` and `num_rejected` per request.
- Next-step draft tokens, if speculative decoding is on.

Three sub-systems live here:
1. **The sampler.** It applies bias, penalties, bad words, temperature, min-p, top-k and top-p, then samples.
2. **Structured output.** A grammar engine on the CPU decides which tokens are legal next. It writes a bitmask. The GPU sets illegal logits to `-inf`.
3. **Speculative decoding.** A drafter guesses k tokens. The target verifies them in one pass. Rejection sampling keeps the output distribution exactly equal to the target distribution (for the "standard" method).

This section describes Model Runner V2 (`vllm/v1/worker/gpu/`). That is the GPU runner at this commit. The CPU runner (`vllm/v1/worker/cpu/`) reuses the same design.

## File map

| Path | What it does |
|---|---|
| `vllm/sampling_params.py` | `SamplingParams`, `StructuredOutputsParams`, `SamplingType`, validation, backend auto-selection for structured output. |
| `vllm/logits_process.py` | Old type alias `LogitsProcessor` (a callable on token list + logits). Only a type; not the V2 interface. |
| `vllm/logprobs.py` | `Logprob` dataclass and `FlatLogprobs`, a compact columnar container for per-position logprobs. |
| `vllm/v1/engine/logprobs.py` | `LogprobsProcessor`: frontend side. Turns `LogprobsLists` from the engine into Python logprob objects and decodes token strings. |
| `vllm/v1/worker/gpu/sample/sampler.py` | `Sampler`: the main logits → token pipeline. |
| `vllm/v1/worker/gpu/sample/states.py` | `SamplingStates`: per-slot temperature, top-k, top-p, min-p, seeds, num_logprobs. |
| `vllm/v1/worker/gpu/sample/logit_bias.py` | `LogitBiasState`: allowed_token_ids, logit_bias and min_tokens in one Triton kernel. |
| `vllm/v1/worker/gpu/sample/penalties.py` | `PenaltiesState`: repetition, frequency and presence penalties; prompt bit mask and output token counts. |
| `vllm/v1/worker/gpu/sample/bad_words.py` | `BadWordsState`: blocks the last token of a banned token sequence. |
| `vllm/v1/worker/gpu/sample/gumbel.py` | Temperature kernel, counter-based random numbers (murmur3), Gumbel-max sampling kernels. |
| `vllm/v1/worker/gpu/sample/min_p.py` | Min-p kernel. |
| `vllm/v1/worker/gpu/sample/greedy_argmax.py` | Split argmax kernel, used by greedy drafters. |
| `vllm/v1/worker/gpu/sample/logprob.py` | Top-k logprobs, ranks, `logprob_token_ids` support, memory-light log-softmax. |
| `vllm/v1/worker/gpu/sample/prompt_logprob.py` | `PromptLogprobsWorker`: logprobs for prompt tokens. |
| `vllm/v1/worker/gpu/sample/output.py` | `SamplerOutput`, `SamplingMaskTensors` (optional export of the kept support set). |
| `vllm/v1/worker/gpu/sample/thinking_budget.py` | `ThinkingBudgetState`: forces the reasoning-end token when a thinking budget runs out. |
| `vllm/v1/worker/gpu/sample/trace_replay.py` | `TraceReplayState`: forces a given token trace but keeps real logprobs (debug and RL). |
| `vllm/v1/worker/gpu/sample/batch_shard.py` | Batch-sharded sampling across TP ranks (`--enable-batch-sharded-sampling`). |
| `vllm/v1/worker/gpu/sample/watermark.py` | Triton kernels for keyed (Philox) Gumbel watermark sampling, also for drafts. |
| `vllm/v1/worker/gpu/sample/logits_processor/interface.py` | V2 `LogitsProcessor` ABC, `LogitsContext`, `LogitsProcRequestState`. |
| `vllm/v1/worker/gpu/sample/logits_processor/loader.py` | Loads custom processors from plugins and from `--logits-processors`. |
| `vllm/v1/sample/ops/topk_topp_sampler.py` | `apply_top_k_top_p()` dispatch, PyTorch fallback, FlashInfer and XPU fused samplers. |
| `vllm/v1/sample/ops/topk_topp_triton.py` | Exact top-k/top-p masking in two Triton launches, without a full sort. |
| `vllm/v1/worker/cpu/sampler.py` | `CPUSampler`: same pipeline for the CPU runner, with CPU versions of each stage. |
| `vllm/v1/structured_output/__init__.py` | `StructuredOutputManager`: grammar compile, bitmask fill, accept, spec-token trim. |
| `vllm/v1/structured_output/backend_types.py` | `StructuredOutputBackend` and `StructuredOutputGrammar` ABCs, `StructuredOutputOptions` enum. |
| `vllm/v1/structured_output/backend_xgrammar.py` | xgrammar backend (`XgrammarBackend`, `XgrammarGrammar`). |
| `vllm/v1/structured_output/backend_guidance.py` | llguidance backend (`GuidanceBackend`, `GuidanceGrammar`). |
| `vllm/v1/structured_output/backend_outlines.py` | outlines_core backend (`OutlinesBackend`, `OutlinesGrammar`). |
| `vllm/v1/structured_output/request.py` | `StructuredOutputRequest`: per-request grammar future and key. |
| `vllm/v1/structured_output/utils.py` | `allocate_token_bitmask()`, `strip_speculative_padding()`, regex timeout, outlines cache. |
| `vllm/v1/worker/gpu/structured_outputs.py` | `StructuredOutputsWorker`: GPU kernel that applies the bitmask to logits. |
| `vllm/config/speculative.py` | `SpeculativeConfig`: all speculative decoding settings. |
| `vllm/v1/worker/gpu/spec_decode/__init__.py` | `init_speculator()`: builds the speculator class named in its config. |
| `vllm/v1/worker/gpu/spec_decode/speculator.py` | `BaseSpeculator` ABC and `DraftModelSpeculator` (draft sampling, draft logits cache). |
| `vllm/v1/worker/gpu/spec_decode/speculator_config.py` | `SpeculatorConfig` registry and capability flags. |
| `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` | `RejectionSampler`: verification entry point, chunking, logprobs. |
| `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | `rejection_sample()` and its Triton kernels: accept test, residual resample, block verification. |
| `vllm/v1/worker/gpu/spec_decode/draft_logits.py` | `DraftLogitsCache`: pre-temperature draft logits for the ratio test. |
| `vllm/v1/worker/gpu/spec_decode/autoregressive/` | `AutoRegressiveSpeculator`: shared draft prefill + multi-step decode loop and CUDA graphs. |
| `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/` | `TargetDependentARSpeculator`: AR drafter that reads target hidden states (base of EAGLE and MTP). |
| `vllm/v1/worker/gpu/spec_decode/eagle/` | EAGLE / EAGLE3 config and `EagleSpeculator`. |
| `vllm/v1/worker/gpu/spec_decode/mtp/`, `multi_module_mtp/`, `gemma4/` | Multi-token-prediction drafters built into model checkpoints. |
| `vllm/v1/worker/gpu/spec_decode/standalone_ar/` | `StandaloneARSpeculator`: a separate small LM as drafter (`method="draft_model"`). |
| `vllm/v1/worker/gpu/spec_decode/ngram/` | `NgramGPUSpeculator`: prompt lookup on the GPU. |
| `vllm/v1/worker/gpu/spec_decode/suffix/` | `SuffixSpeculator`: suffix matching plus a corpus of finished responses, on the GPU. |
| `vllm/v1/worker/gpu/spec_decode/dflash/`, `dflash2/`, `dspark/`, `dspine/`, `lilicorr/`, `xpress/`, `dfly/` | Parallel (one-pass, block) drafters and their variants. |
| `vllm/v1/worker/gpu/spec_decode/single_forward/` | Config for drafting from a mask canvas inside the target forward (no draft model). |
| `vllm/v1/worker/gpu/spec_decode/extract_hidden_states.py` | Speculator that only caches hidden states; its drafts are always accepted. |
| `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py` | `AdaptiveVerificationManager`: trims the draft budget per step by cost and confidence. |
| `vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py` | `OnlineAcceptanceEstimator`: online logistic model of per-position acceptance. |
| `vllm/v1/worker/gpu/spec_decode/fly.py` | Entropy helper for the lossy FLy deferred-verification method. |
| `vllm/v1/worker/gpu/spec_decode/utils.py` | `DraftTokensHandler`: async copy of drafts to the scheduler. |
| `vllm/v1/spec_decode/metrics.py` | `SpecDecodingStats`, log and Prometheus metrics for acceptance. |
| `vllm/v1/spec_decode/dynamic/utils.py` | Parse the batch-size → k schedule for dynamic speculative decoding. |
| `vllm/v1/watermarking/` | Gumbel watermarker and detector, Philox PRF, `GPUWatermarkSampler`, draft-side watermarking. |

## How it works, step by step

### 1. Where sampling sits in one engine step

`EngineCore` (`vllm/v1/engine/core.py`) runs one step like this:

1. `scheduler.schedule()` builds a `SchedulerOutput`.
2. `model_executor.execute_model(scheduler_output, non_block=True)` starts the GPU forward pass.
3. While the GPU works, the CPU calls `scheduler.get_grammar_bitmask(scheduler_output)`. This computes the grammar bitmask. So grammar work overlaps with the forward pass.
4. `model_executor.sample_tokens(grammar_output)` runs the sampling part.

On the GPU worker, `GPUModelRunner.sample_tokens()` (`vllm/v1/worker/gpu/model_runner.py`) calls `GPUModelRunner.sample()`. That function does this, in order:

1. Compute logits from the hidden states of the sampling rows. With batch-sharded sampling, each TP rank computes partial-vocab logits, then `all_to_all_vocab_shards()` gives each rank full-vocab logits for its own requests.
2. If `model_config.masked_token_ids` is set, fill those columns with `-inf`.
3. If a `GrammarOutput` exists, call `StructuredOutputsWorker.apply_grammar_bitmask()`. It writes `-inf` in place for illegal tokens.
4. If the batch has no draft tokens, call `Sampler.__call__()`. Else call `RejectionSampler.__call__()` with `speculator.draft_logits`.
5. With batch sharding, `gather_sampler_output()` collects the per-rank results.

After that, `postprocess_sampled()` appends the new tokens to `req_states.all_token_ids` and updates `output_bin_counts` for penalties. Then the speculator runs `propose()` for the next step.

### 2. Per-request parameters live in persistent GPU tables

vLLM batches many requests. Each request can have different settings. vLLM does not build new tensors each step. Instead, each request owns a **slot** (`req_idx`) in fixed-size tables of length `max_num_reqs`.

`Sampler.add_request(req_idx, sampling_params)` writes the request's values into these tables:
- `SamplingStates.add_request()` writes temperature, top_k, top_p, min_p, seed and num_logprobs.
- Each built-in processor (`LogitBiasState`, `PenaltiesState`, `BadWordsState`) and each custom processor writes its own values.
- `ThinkingBudgetState.add_request()` writes the thinking budget.

The tables are `UvaBackedTensor` or `StagedWriteTensor` (`vllm/v1/worker/gpu/buffer_utils.py`). The host writes into a numpy view. `apply_staged_writes()` later copies the changes to the device once per step. The GPU kernels then read values by slot: `req_state_idx = expanded_idx_mapping[row]`.

<figure class="dg">
<svg viewBox="0 0 500 306" role="img" aria-label="Each logits row maps through expanded_idx_mapping to a request slot. Per-slot settings sit in GPU tables. add_request writes a host numpy view, and apply_staged_writes copies it to the GPU once per step."><title>Each logits row maps through expanded_idx_mapping to a request slot. Per-slot settings sit in GPU tables. add_request writes a host numpy view, and apply_staged_writes copies it to the GPU once per step.</title><desc>A kernel finds each row's settings by slot number. New settings reach the GPU table in one copy per step.</desc>
<defs><marker id="vl09aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl09ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="46">logits rows</text>
<text class="s ac" x="213" y="46" text-anchor="middle">expanded_idx_mapping</text>
<text class="s m" x="300" y="34">GPU tables (per slot)</text>
<rect class="bx" x="16" y="58" width="110" height="30" rx="5"/><text class="mono" x="71" y="78" text-anchor="middle">row 0</text>
<rect class="bx" x="16" y="100" width="110" height="30" rx="5"/><text class="mono" x="71" y="120" text-anchor="middle">row 1</text>
<rect class="bx" x="16" y="142" width="110" height="30" rx="5"/><text class="mono" x="71" y="162" text-anchor="middle">row 2</text>
<text class="s m" x="16" y="194">[rows, V]</text>
<rect class="bx" x="300" y="44" width="184" height="26"/>
<text class="s m" x="322" y="62" text-anchor="middle">slot</text><text class="s m" x="379" y="62" text-anchor="middle">temp</text><text class="s m" x="449" y="62" text-anchor="middle">top_k</text>
<rect class="bxa" x="300" y="70" width="184" height="26"/><text class="mono s" x="322" y="88" text-anchor="middle">0</text><text class="mono s" x="379" y="88" text-anchor="middle">0.7</text><text class="mono s" x="449" y="88" text-anchor="middle">50</text>
<rect class="bx" x="300" y="96" width="184" height="26"/><text class="mono s m" x="322" y="114" text-anchor="middle">1</text><text class="s m" x="379" y="114" text-anchor="middle">–</text><text class="s m" x="449" y="114" text-anchor="middle">–</text>
<rect class="bxa" x="300" y="122" width="184" height="26"/><text class="mono s" x="322" y="140" text-anchor="middle">2</text><text class="mono s" x="379" y="140" text-anchor="middle">0.0</text><text class="mono s" x="449" y="140" text-anchor="middle">V</text>
<rect class="bx" x="300" y="148" width="184" height="26"/><text class="mono s m" x="322" y="166" text-anchor="middle">3</text><text class="s m" x="379" y="166" text-anchor="middle">–</text><text class="s m" x="449" y="166" text-anchor="middle">–</text>
<rect class="bxa" x="300" y="174" width="184" height="26"/><text class="mono s" x="322" y="192" text-anchor="middle">4</text><text class="mono s" x="379" y="192" text-anchor="middle">1.0</text><text class="mono s" x="449" y="192" text-anchor="middle">V</text>
<rect class="bx" x="300" y="200" width="184" height="26"/><text class="mono s m" x="322" y="218" text-anchor="middle">5</text><text class="s m" x="379" y="218" text-anchor="middle">–</text><text class="s m" x="449" y="218" text-anchor="middle">–</text>
<path class="gr" d="M344,44 V226 M414,44 V226"/>
<path class="la" d="M126,73 L298,135" marker-end="url(#vl09ab)"/>
<path class="la" d="M126,115 L298,83" marker-end="url(#vl09ab)"/>
<path class="la" d="M126,157 L298,187" marker-end="url(#vl09ab)"/>
<rect class="bx" x="16" y="262" width="138" height="34" rx="5"/><text class="mono s" x="85" y="283" text-anchor="middle">add_request()</text>
<path class="ln" d="M154,279 H170" marker-end="url(#vl09aa)"/>
<rect class="bx" x="172" y="262" width="130" height="34" rx="5"/><text class="s" x="237" y="283" text-anchor="middle">host numpy view</text>
<path class="ln" d="M302,279 H318" marker-end="url(#vl09aa)"/>
<rect class="bxa" x="320" y="262" width="172" height="34" rx="5"/><text class="mono s" x="406" y="283" text-anchor="middle">apply_staged_writes()</text>
<path class="la" d="M406,262 V230" marker-end="url(#vl09ab)"/>
<text class="s m" x="398" y="250" text-anchor="end">once per step</text>
</svg>
<figcaption>A kernel finds each row's settings by slot number. New settings reach the GPU table in one copy per step.</figcaption>
</figure>

`add_request()` also returns flags:
- `needs_logits_processing[req_idx]`: this request needs any change to its logits.
- `may_mask_logits[req_idx]`: this request may set some logits to `-inf` (filters, forcing, processors).

The sampler reads these flags on the host with `idx_mapping_np`. If no request in the batch needs a stage, the stage skips its kernel launch. This avoids GPU work and avoids a CPU-GPU sync.

Special defaults in `SamplingStates.__init__()`:
- `top_k` is filled with `vocab_size` (means "off"). `top_k <= 0` or `> vocab_size` also becomes `vocab_size`.
- `top_p` is filled with `1.0` (off).
- `seed`: if the user gave no seed, `add_request()` draws a random int64 with numpy. `seeds_set[req_idx]` records whether the user gave one.
- `num_logprobs`: `-1` (`NO_LOGPROBS`) means none. `logprobs=-1` from the user becomes `vocab_size`.

`SamplingParams.__post_init__()` also normalizes values before this point:
- A temperature in `(0, 0.01)` is raised to `_MAX_TEMP = 1e-2`, to avoid NaN or inf.
- If `temperature < 1e-5` (`_SAMPLING_EPS`), it is greedy: top_p is set to 1, top_k to 0, min_p to 0.
- `seed=-1` becomes `None`.

### 3. The logits → token pipeline (exact code order)

`Sampler.__call__()` calls `Sampler.sample()`, which calls `Sampler.apply_sampling_params(..., skip_top_k_top_p=True)` and then `Sampler._sample_random()`.

Before the sampler, the model runner already applied two masks (step 2 and 3 in section 1). The full order for one row is:

| # | Stage | Code | Effect |
|---|---|---|---|
| 0a | Fixed token mask | `GPUModelRunner.sample()` | `logits[:, masked_token_ids] = -inf` |
| 0b | Grammar bitmask | `StructuredOutputsWorker.apply_grammar_bitmask()` | Illegal tokens → `-inf` |
| 1 | Copy to FP32 | `Sampler.apply_sampling_params()` | New contiguous FP32 tensor. Skipped if no request needs processing. |
| 2 | Allowed token ids | `_bias_kernel` in `logit_bias.py` | All tokens → `-inf`, then restore the allowed ones. |
| 3 | Logit bias | same kernel | `logits[tok] += bias[tok]` |
| 4 | Min tokens | same kernel | If `pos + 1 < prompt_len + min_tokens`, stop tokens → `-inf`. |
| 5 | Penalties | `_penalties_kernel` in `penalties.py` | Repetition (scale), then frequency and presence (subtract). |
| 6 | Bad words | `_bad_words_kernel` in `bad_words.py` | Last token of a matched banned sequence → `-inf`. |
| 7 | Custom processors | `LogitsProcessor.apply()` | User code. |
| 8 | Thinking budget | `ThinkingBudgetState.apply()` | Forces the reasoning-end token if the budget is used up. |
| 9 | Temperature | `_temperature_kernel` in `gumbel.py` | `logits /= T` (skipped for T = 0 or 1). |
| 10 | Min-p | `_min_p_kernel` in `min_p.py` | Drop tokens with `p < min_p * p_max`. |
| 11 | Top-k / top-p | `apply_top_k_top_p()` in `vllm/v1/sample/ops/topk_topp_sampler.py` | Keep k best, then smallest prefix with mass ≥ p. |
| 12 | Sample | `gumbel_sample()` or a fused FlashInfer/XPU sampler | One token per row. |
| 13 | Logprobs | `compute_topk_scores()` in `logprob.py` | From raw or processed logits, by `logprobs_mode`. |

Note: the list in `Sampler.__init__()` is `[logit_bias_state, penalties_state, bad_words_state, *custom]`. The comment says the order matters: "bias adds, penalties scale, so the two do not commute." So in this code, min_tokens runs inside the bias kernel, before penalties. Bad words run after penalties.

<figure class="dg">
<svg viewBox="0 0 500 486" role="img" aria-label="The order of logits stages for one row: two masks in the model runner, then the Sampler stages from FP32 copy to top-k and top-p, then sampling and logprobs. A side panel shows bias and repetition penalty give different results in different order."><title>The order of logits stages for one row: two masks in the model runner, then the Sampler stages from FP32 copy to top-k and top-p, then sampling and logprobs. A side panel shows bias and repetition penalty give different results in different order.</title><desc>The model runner masks first, then the Sampler runs its stages in a fixed order. Bias comes before penalties, and the order changes the result.</desc>
<defs><marker id="vl09ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="16" y="16" width="196" height="24" rx="4"/><text class="s" x="114" y="33" text-anchor="middle">masked_token_ids → −∞</text>
<path class="ln" d="M114,40 V50" marker-end="url(#vl09ba)"/>
<rect class="bx" x="16" y="52" width="196" height="24" rx="4"/><text class="s" x="114" y="69" text-anchor="middle">grammar bitmask → −∞</text>
<path class="ln" d="M114,76 V86" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="88" width="196" height="24" rx="4"/><text class="s" x="114" y="105" text-anchor="middle">copy to FP32</text>
<path class="ln" d="M114,112 V122" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="124" width="196" height="24" rx="4"/><text class="s" x="114" y="141" text-anchor="middle">allowed+bias+min_tokens</text>
<path class="ln" d="M114,148 V158" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="160" width="196" height="24" rx="4"/><text class="s" x="114" y="177" text-anchor="middle">penalties</text>
<path class="ln" d="M114,184 V194" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="196" width="196" height="24" rx="4"/><text class="s" x="114" y="213" text-anchor="middle">bad words</text>
<path class="ln" d="M114,220 V230" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="232" width="196" height="24" rx="4"/><text class="s" x="114" y="249" text-anchor="middle">custom processors</text>
<path class="ln" d="M114,256 V266" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="268" width="196" height="24" rx="4"/><text class="s" x="114" y="285" text-anchor="middle">thinking budget</text>
<path class="ln" d="M114,292 V302" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="304" width="196" height="24" rx="4"/><text class="s" x="114" y="321" text-anchor="middle">temperature: x / T</text>
<path class="ln" d="M114,328 V338" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="340" width="196" height="24" rx="4"/><text class="s" x="114" y="357" text-anchor="middle">min-p</text>
<path class="ln" d="M114,364 V374" marker-end="url(#vl09ba)"/>
<rect class="bxa" x="16" y="376" width="196" height="24" rx="4"/><text class="s" x="114" y="393" text-anchor="middle">top-k, then top-p</text>
<path class="ln" d="M114,400 V410" marker-end="url(#vl09ba)"/>
<rect class="bxo" x="16" y="412" width="196" height="24" rx="4"/><text class="s" x="114" y="429" text-anchor="middle">Gumbel-max sample</text>
<path class="ln" d="M114,436 V446" marker-end="url(#vl09ba)"/>
<rect class="bx" x="16" y="448" width="196" height="24" rx="4"/><text class="s" x="114" y="465" text-anchor="middle">logprobs</text>
<path class="ln" d="M220,16 h6 V76 h-6"/>
<text class="s" x="234" y="40">GPUModelRunner</text><text class="s mono m" x="234" y="56">.sample()</text>
<path class="ln" d="M220,88 h6 V400 h-6"/>
<text class="s ac" x="234" y="108">Sampler.</text><text class="s mono ac" x="234" y="124">apply_sampling_params()</text>
<text class="s m" x="234" y="148">a stage skips its launch</text><text class="s m" x="234" y="164">if no row needs it</text>
<path class="ln" d="M220,412 h6 V472 h-6"/>
<text class="s" x="234" y="446">one token per row</text>
<rect class="bx" x="236" y="192" width="256" height="196" rx="6"/>
<text class="h" x="248" y="214">Order matters</text>
<text class="s" x="248" y="238">seen token: logit 2.0</text>
<text class="s" x="248" y="256">bias +1, repetition r = 2</text>
<text class="s m" x="248" y="282">bias first (this code):</text>
<text class="s mono ok" x="248" y="300">(2.0 + 1) / 2 = 1.5</text>
<text class="s m" x="248" y="326">penalty first:</text>
<text class="s mono wa" x="248" y="344">2.0 / 2 + 1 = 2.0</text>
<text class="s" x="248" y="372">add and scale do not commute</text>
</svg>
<figcaption>The model runner masks first, then the Sampler runs its stages in a fixed order. Bias comes before penalties, and the order changes the result.</figcaption>
</figure>

#### 3.1 Allowed tokens, logit bias and min tokens (`logit_bias.py`)

`LogitBiasState` stores three per-slot lists, each with a fixed maximum:
- `allowed_token_ids`, up to `MAX_NUM_ALLOWED_TOKEN_IDS = 1024`.
- `logit_bias` keys and values, up to `MAX_NUM_LOGIT_BIAS_TOKENS = 1024`.
- `stop_token_ids` for min_tokens, up to `MAX_NUM_STOP_TOKEN_IDS = 128`. These come from `sampling_params.all_stop_token_ids` (user stop ids plus EOS).

One Triton program handles one logits row. It does the three steps in order. For min_tokens, `min_lens[req] = prompt_len + min_tokens`. The row's position `pos` is known, so `pos + 1 < min_len` means "still too short". Then the stop tokens get `-inf`.

A special case: with structured output, the grammar may allow only the stop token. Then masking it would leave all logits at `-inf`. So `restore_when_all_masked` is set for structured-output requests. The kernel scans the row. If the row max is `-inf`, it restores the saved stop-token logits.

#### 3.2 Penalties (`penalties.py`)

`PenaltiesState` keeps two big tables:
- `prompt_bin_mask[max_num_reqs, ceil(V/32)]` (int32): one bit per vocab token. The bit is 1 if the token is in the prompt.
- `output_bin_counts[max_num_reqs, V]` (int32): how many times each token was generated.

When a request with penalties joins, `apply_staged_writes()` runs `bincount()`. The `_bincount_kernel` sets prompt bits with `atomic_or` and counts output tokens with `atomic_add`. It also counts output tokens that already exist after a preemption (`prefill_len > prompt_len`). After each step, `post_update()` (called from `postprocess_sampled()`) adds new tokens to `output_bin_counts`.

The penalty kernel, per row and per vocab block:
1. Load the base `output_bin_counts`.
2. Under speculative decoding, a request has several rows. Row j must also count the draft tokens at local positions 1..j. The kernel adds them in a loop over `expanded_local_pos`.
3. Repetition penalty `r`: for tokens seen in the prompt or the output, `logit = logit / r` if positive, `logit * r` if negative.
4. Frequency penalty: `logit -= freq * count`.
5. Presence penalty: `logit -= pres * (count > 0)`.

So repetition uses prompt and output. Frequency and presence use only the output.

#### 3.3 Bad words (`bad_words.py`)

`SamplingParams.update_from_tokenizer()` turns each bad word into token ids, with and without a leading space. `BadWordsState` flattens them per slot with offsets. Limits are `VLLM_MAX_NUM_BAD_WORDS` (128) and `VLLM_MAX_BAD_WORDS_TOTAL_TOKENS` (1024).

The kernel grid is `(rows, bad_words)`. For one bad word `[t1 … tn]`, it checks whether the last `n-1` generated tokens equal `t1 … t(n-1)`. If yes, `logits[tn] = -inf`. For draft rows, the recent tokens may be draft tokens. The kernel reads those from `input_ids` instead of from the committed history.

#### 3.4 Custom logits processors (`logits_processor/`)

The V2 interface is `LogitsProcessor` in `interface.py`. A subclass implements:
- `validate_params(sampling_params)`: runs at request admission in the frontend.
- `add_request(req_idx, sampling_params) -> bool`: set per-slot state. Return whether it modifies logits.
- `apply_staged_writes()`: flush host writes to device.
- `apply(logits, ctx) -> Tensor`: edit logits for the whole batch.

`LogitsContext` gives the row layout (`expanded_idx_mapping`, `pos`, `input_ids`, `expanded_local_pos`). `LogitsProcRequestState` gives read-only token history (`all_token_ids`, `prompt_len`, `total_len`).

`build_custom_logits_processors()` in `loader.py` loads classes from installed plugins (entry-point group `LOGITSPROCS_GROUP`) and from `ModelConfig.logits_processors` (`--logits-processors`). It rejects old V1-interface plugins. The old type alias in `vllm/logits_process.py` is only a callable signature; the V2 runner does not use it.

#### 3.5 Thinking budget (`thinking_budget.py`)

This is active only when the reasoning config has start, end and natural-end token ids. For a request with `thinking_token_budget`, the kernel tracks the last reasoning-start and reasoning-end markers in the history (with a cache, `cached_scan_pos`). When the request is inside reasoning and the budget is used, the kernel forces the reasoning-end tokens. It runs after custom processors, so no later stage can scale away the forced token.

#### 3.6 Temperature, min-p, top-k and top-p

- `SamplingStates.apply_temperature()` skips the launch if every row has T ∈ {0, 1}. The kernel divides by T. Greedy rows keep their logits (T = 0 means argmax later).
- `apply_min_p()` finds the row max `m`, then sets logits below `m + log(min_p)` to `-inf`. In probability terms: drop tokens with `p < min_p * p_max`.
- `get_top_k_top_p()` returns `None` for top_k if no row uses it, and the same for top_p.
- `apply_top_k_top_p()` dispatches:
  - Triton path (`topk_topp_triton.apply_top_k_top_p_triton()`) if Triton is available and vocab ≤ 2^20. It builds per-row maxima of groups of 16 and 256 logits. Then it selects exactly the kept set with histograms, without sorting the full vocab. It keeps exactly k logits (ties broken by lowest index), then the smallest prefix whose mass reaches p.
  - CPU path `apply_top_k_top_p_cpu()` on CPU platforms.
  - PyTorch fallback `apply_top_k_top_p_pytorch()`: sort ascending, mask below the k-th value, softmax, cumulative sum, mask where `cumsum <= 1 - p`, keep at least one, scatter back.

#### 3.7 Sampling: seeded Gumbel-max

The default sampler does not call `torch.multinomial`. It uses the **Gumbel-max trick**: if `g_i = -log(-log(u_i))` with `u_i` uniform, then `argmax_i(logit_i + g_i)` is a sample from `softmax(logit)`.

`gumbel_sample()` in `gumbel.py` launches `_gumbel_sample_kernel` on a grid `(rows, vocab_blocks)` with `BLOCK_SIZE = 1024`. Each program computes the noisy max of its block. `_gumbel_combine_kernel` picks the best block per row.

The random numbers are **counter-based**, not from a generator object. `murmur3_uniform32(seed, pos, token_id)` hashes three numbers into a uniform value. This has important results:
- The draw depends only on the request seed, the token position and the token id. It does not depend on batch size or batch order. So a request with a fixed seed is reproducible.
- No `torch.Generator` per request is needed. All requests sample in one kernel.
- The drafter adds `_DRAFT_NOISE_SALT = 1 << 30` to `pos` when `is_drafting=True`. So draft noise and target noise never share a stream. The comment says this is required because verification is a ratio test, not a Gumbel coupling.
- For T = 0, `gumbel_noised_argmax()` adds no noise. It is a plain argmax.
- `use_fp64_gumbel` (`ModelConfig.use_fp64_gumbel`) switches to 64-bit uniforms. The FP32 path uses a stable `log1p` series for the winning tail.

<figure class="dg">
<svg viewBox="0 0 500 384" role="img" aria-label="Seed, position and token id are hashed by murmur3 into a uniform number u, turned into Gumbel noise g and added to the logit. The kernel splits a row into blocks of 1024 tokens, takes the noisy max of each block, and a combine kernel picks the best block."><title>Seed, position and token id are hashed by murmur3 into a uniform number u, turned into Gumbel noise g and added to the logit. The kernel splits a row into blocks of 1024 tokens, takes the noisy max of each block, and a combine kernel picks the best block.</title><desc>The noise comes from a hash of seed, position and token id, so a seeded request gets the same token in any batch.</desc>
<defs><marker id="vl09ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl09cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="16" y="16" width="88" height="30" rx="5"/><text x="60" y="36" text-anchor="middle">seed</text>
<rect class="bx" x="116" y="16" width="88" height="30" rx="5"/><text x="160" y="36" text-anchor="middle">pos</text>
<rect class="bx" x="216" y="16" width="88" height="30" rx="5"/><text x="260" y="36" text-anchor="middle">token id</text>
<path class="ln" d="M60,46 V74" marker-end="url(#vl09ca)"/><path class="ln" d="M160,46 V74" marker-end="url(#vl09ca)"/><path class="ln" d="M260,46 V74" marker-end="url(#vl09ca)"/>
<rect class="bxa" x="16" y="76" width="290" height="32" rx="5"/><text class="mono s" x="161" y="97" text-anchor="middle">murmur3_uniform32(seed, pos, tok)</text>
<path class="la" d="M161,108 V130" marker-end="url(#vl09cb)"/>
<rect class="bxa" x="16" y="132" width="290" height="32" rx="5"/><text class="s" x="161" y="153" text-anchor="middle">u ∈ (0,1)  →  g = −log(−log u)</text>
<path class="la" d="M161,164 V186" marker-end="url(#vl09cb)"/>
<rect class="bxa" x="16" y="188" width="290" height="32" rx="5"/><text class="s" x="161" y="209" text-anchor="middle">noisy = logit + g</text>
<text class="s" x="324" y="30">depends only on</text>
<text class="s ac" x="324" y="48">seed, pos, token id</text>
<text class="s ok" x="324" y="74">same seed ⇒ same token,</text>
<text class="s ok" x="324" y="92">any batch size or order</text>
<text class="s" x="324" y="126">draft rows: pos + 2³⁰</text>
<text class="s m" x="324" y="144">own noise stream</text>
<text class="s" x="324" y="178">T = 0: no noise,</text>
<text class="s m" x="324" y="196">plain argmax</text>
<line class="gr" x1="16" y1="236" x2="484" y2="236"/>
<text class="s m" x="16" y="258">one row: grid (rows, vocab_blocks), BLOCK_SIZE = 1024</text>
<rect class="bx" x="16" y="270" width="84" height="30" rx="4"/><text class="mono s" x="58" y="290" text-anchor="middle">0–1023</text>
<rect class="bx" x="104" y="270" width="84" height="30" rx="4"/><text class="mono s" x="146" y="290" text-anchor="middle">1024–2047</text>
<rect class="bx" x="192" y="270" width="84" height="30" rx="4"/><text class="mono s" x="234" y="290" text-anchor="middle">2048–3071</text>
<rect class="bx" x="280" y="270" width="40" height="30" rx="4"/><text class="m" x="300" y="290" text-anchor="middle">…</text>
<path class="ln" d="M58,300 V326" marker-end="url(#vl09ca)"/><path class="ln" d="M146,300 V326" marker-end="url(#vl09ca)"/><path class="ln" d="M234,300 V326" marker-end="url(#vl09ca)"/><path class="ln" d="M300,300 V326" marker-end="url(#vl09ca)"/>
<text class="s m" x="66" y="318">max</text>
<rect class="bxa" x="16" y="328" width="304" height="32" rx="5"/><text class="mono s" x="168" y="349" text-anchor="middle">_gumbel_combine_kernel</text>
<path class="la" d="M320,344 H346" marker-end="url(#vl09cb)"/>
<rect class="bxo" x="348" y="328" width="136" height="32" rx="5"/><text x="416" y="349" text-anchor="middle">1 token</text>
<text class="s m" x="16" y="378">each block keeps its noisy max; combine picks the best</text>
</svg>
<figcaption>The noise comes from a hash of seed, position and token id, so a seeded request gets the same token in any batch.</figcaption>
</figure>

`Sampler.sample()` can use a fused sampler instead (`flashinfer_sample()` or `xpu_sample()`). It does so only when all of these are true: some row uses top-k or top-p; no row is greedy; no row has an explicit seed; processed logprobs are not requested. FlashInfer samples without sorting by its own rejection method. These fused paths do not honor per-request seeds, which is why seeded rows use the Gumbel path.

#### 3.8 Logprobs (`logprob.py`)

`Sampler.get_logprobs_dims()` returns `None` if no row wants logprobs. Then nothing is computed.

Otherwise `compute_topk_scores()`:
- Builds a token-id matrix per row: column 0 is the sampled token, then the top-`num_logprobs` tokens (`torch.topk`), or the user's `logprob_token_ids`.
- Computes scores. In logprob modes, `compute_token_logprobs()` runs `_topk_log_softmax_kernel`. It finds max and log-sum-exp per row and emits values only at the needed ids. It never builds a full `[B, V]` logprob tensor.
- Computes the rank of the sampled token with `_ranks_kernel`.

`ModelConfig.logprobs_mode` chooses the source:
- `raw_logprobs` (default) and `raw_logits`: from logits before any sampling parameter.
- `processed_logprobs` and `processed_logits`: from logits after penalties, temperature and filters.

The result is a `LogprobsTensors` (`vllm/v1/outputs.py`). It goes back to the frontend. There, `LogprobsProcessor.update_from_output()` (`vllm/v1/engine/logprobs.py`) turns rows into `Logprob` objects or a `FlatLogprobs` container (`vllm/logprobs.py`) and decodes token strings. `FlatLogprobs` stores columns in numpy arrays, so it creates fewer Python objects.

Prompt logprobs use a separate path: `PromptLogprobsWorker.compute_prompt_logprobs()` in `prompt_logprob.py`. It runs after sampling, on the prompt hidden states, in chunks.

#### 3.9 Other sampler features

- `TraceReplayState` (`trace_replay.py`): if `SamplingParams.trace_decode_token_ids` is set, the sampled token is overwritten by the trace token. Logprobs are still real. It is enabled by `ModelConfig.enable_trace_replay`.
- `SamplingMaskTensors` (`output.py`): if `ModelConfig.return_sampling_mask` is set, the sampler exports the kept token set per row. FlashInfer and XPU fused samplers are then off.
- `num_nans`: if `VLLM_COMPUTE_NANS_IN_LOGITS=1`, `get_num_nans()` counts NaNs in raw logits.
- Batch-sharded sampling (`batch_shard.py`): `BatchSharder.shard_sampler_inputs()` assigns each request to one TP rank. Each rank samples only its own requests. It is on when `ParallelConfig.enable_batch_sharded_sampling` is true and the model has `compute_logits_local`.

#### 3.10 CPU sampler (short)

`CPUSampler` in `vllm/v1/worker/cpu/sampler.py` copies the GPU design. It has `CPUSamplingStates`, `CPUThinkingBudgetState`, `CPUTraceReplayState` and CPU logits processors (`CPULogitBiasState`, `CPUPenalties`, `CPUBadWords`). `_sample_random()` applies top-k/top-p and then calls `gumbel_sample()` from `vllm/v1/worker/cpu/gumbel.py`. It never uses a fused sampler.

### 4. Structured output

Structured output forces the model to produce text that matches a JSON schema, regex, choice list, grammar (EBNF or Lark) or structural tag. The rule is: **compile the grammar on the scheduler side (CPU), fill a bitmask on the CPU, apply the bitmask on the GPU logits.**

```mermaid
sequenceDiagram
    accTitle: 4. Structured output
    accDescr: Sequence: _validate_structured_outputs picks backend; EngineCoreRequest; grammar_init(req); thread pool: backend.compile_grammar(); schedule() waits until grammar is ready; ...
    participant FE as Frontend (SamplingParams)
    participant EC as EngineCore
    participant SOM as StructuredOutputManager
    participant SCH as Scheduler
    participant GPU as GPUModelRunner
    FE->>FE: _validate_structured_outputs picks backend
    FE->>EC: EngineCoreRequest
    EC->>SOM: grammar_init(req)
    SOM->>SOM: thread pool: backend.compile_grammar()
    SCH->>SCH: schedule() waits until grammar is ready
    EC->>GPU: execute_model (forward, non-blocking)
    EC->>SCH: get_grammar_bitmask()
    SCH->>SOM: grammar_bitmask(): fill rows, rollback
    EC->>GPU: sample_tokens(GrammarOutput)
    GPU->>GPU: apply_grammar_bitmask() then sampler
    GPU-->>SCH: sampled tokens
    SCH->>SOM: accept_tokens(): advance grammar
```

#### 4.1 Backend choice

`StructuredOutputsParams` (`vllm/sampling_params.py`) holds one of `json`, `regex`, `choice`, `grammar`, `json_object`, `structural_tag`. Its private field `_backend` is set during request validation. With backend `"auto"` (`StructuredOutputsConfig.backend`), the code does this:
1. Lark grammars for Mistral Tekken tokenizers go to `guidance`.
2. Else try `validate_xgrammar_grammar()`. If it passes, use `xgrammar`.
3. If xgrammar rejects the request, use `guidance`, unless the tokenizer is a non-Tekken Mistral tokenizer or the JSON schema has features guidance does not support. Then use `outlines`.

The available backends at this commit are `xgrammar`, `guidance` and `outlines` (`StructuredOutputsBackend` in `vllm/config/structured_outputs.py`). There is no lm-format-enforcer backend at this commit.

#### 4.2 Grammar compile (async, CPU)

`EngineCore` calls `StructuredOutputManager.grammar_init(req)` when a request arrives. It submits `_create_grammar()` to a thread pool (`executor`, half the CPUs). The result is a `Future` stored in `StructuredOutputRequest.grammar`. The scheduler checks `is_grammar_ready` before it schedules the request. In `external_launcher` mode, compile is synchronous, so that all TP ranks see the same state.

Backend compile:
- `XgrammarBackend.compile_grammar()` uses `xgr.GrammarCompiler` methods (`compile_json_schema`, `compile_grammar`, `compile_lark`, `compile_regex`, `compile_structural_tag`). It returns an `XgrammarGrammar` that wraps `xgr.GrammarMatcher` with `max_rollback_tokens = num_speculative_tokens`.
- `GuidanceBackend.compile_grammar()` builds an `llguidance.LLMatcher`.
- `OutlinesBackend.compile_grammar()` converts JSON schema or choice to a regex, then builds an `oc.Index` and an `oc.Guide`. Indexes are cached on disk.

Every grammar implements `StructuredOutputGrammar`: `accept_tokens()`, `validate_tokens()`, `rollback()`, `fill_bitmask()`, `is_terminated()`, `reset()`.

#### 4.3 Bitmask fill (CPU)

`Scheduler.get_grammar_bitmask()` (`vllm/v1/core/sched/scheduler.py`) lists the scheduled requests that use structured output and are not mid-prefill. It calls `StructuredOutputManager.grammar_bitmask()`.

The bitmask is an int32 tensor `[rows, ceil(V/32)]` from `allocate_token_bitmask()`. Bit `t` of a row is 1 if token `t` is allowed. Each request owns `mask_stride = num_spec_tokens + 1` rows: one row for each draft position and one for the bonus token.

For speculative decoding, the manager fills row 0 from the current grammar state. Then it feeds draft token 1 to the grammar with `accept_tokens()` and fills row 1. It continues for each draft token. At the end, it calls `grammar.rollback(n)` so the grammar returns to the committed state. If a draft token is invalid or is `-1` padding, the following rows are filled "all allowed", because those positions will be rejected anyway.

<figure class="dg">
<svg viewBox="0 0 500 384" role="img" aria-label="The grammar bitmask has k plus 1 rows per request. With k equal 2, request A fills row 0 from the grammar state and rows 1 and 2 after accepting each draft. Request B has an invalid first draft, so its later rows allow everything. One 32-bit word unpacks to one bit per token; a 0 bit sets that logit to minus infinity."><title>The grammar bitmask has k plus 1 rows per request. With k equal 2, request A fills row 0 from the grammar state and rows 1 and 2 after accepting each draft. Request B has an invalid first draft, so its later rows allow everything. One 32-bit word unpacks to one bit per token; a 0 bit sets that logit to minus infinity.</title><desc>Each request gets one mask row per draft position plus the bonus row. On the GPU, every 0 bit turns its token's logit into −∞.</desc>
<text class="h" x="16" y="22">bitmask [rows, ⌈V/32⌉] int32</text>
<text class="mono s" x="16" y="56">A row 0</text>
<rect class="bxa" x="110" y="40" width="34" height="22" rx="3"/>
<rect class="bxa" x="146" y="40" width="34" height="22" rx="3"/>
<rect class="bxa" x="182" y="40" width="34" height="22" rx="3"/>
<text class="m" x="236" y="56" text-anchor="middle">…</text>
<text class="s" x="262" y="56">fill from grammar state</text>
<text class="mono s" x="16" y="80">A row 1</text>
<rect class="bxa" x="110" y="64" width="34" height="22" rx="3"/>
<rect class="bxa" x="146" y="64" width="34" height="22" rx="3"/>
<rect class="bxa" x="182" y="64" width="34" height="22" rx="3"/>
<text class="m" x="236" y="80" text-anchor="middle">…</text>
<text class="s" x="262" y="80">accept d1, then fill</text>
<text class="mono s" x="16" y="104">A row 2</text>
<rect class="bxa" x="110" y="88" width="34" height="22" rx="3"/>
<rect class="bxa" x="146" y="88" width="34" height="22" rx="3"/>
<rect class="bxa" x="182" y="88" width="34" height="22" rx="3"/>
<text class="m" x="236" y="104" text-anchor="middle">…</text>
<text class="s" x="262" y="104">accept d2, fill (bonus)</text>
<text class="mono s" x="16" y="136">B row 0</text>
<rect class="bxa" x="110" y="120" width="34" height="22" rx="3"/>
<rect class="bxa" x="146" y="120" width="34" height="22" rx="3"/>
<rect class="bxa" x="182" y="120" width="34" height="22" rx="3"/>
<text class="m" x="236" y="136" text-anchor="middle">…</text>
<text class="s" x="262" y="136">fill from grammar state</text>
<text class="mono s" x="16" y="160">B row 1</text>
<rect class="bxo" x="110" y="144" width="106" height="22" rx="3"/><text class="s" x="163" y="160" text-anchor="middle">all 1s</text>
<text class="m" x="236" y="160" text-anchor="middle">…</text>
<text class="s wa" x="262" y="160">d1 invalid → all allowed</text>
<text class="mono s" x="16" y="184">B row 2</text>
<rect class="bxo" x="110" y="168" width="106" height="22" rx="3"/><text class="s" x="163" y="184" text-anchor="middle">all 1s</text>
<text class="m" x="236" y="184" text-anchor="middle">…</text>
<text class="s m" x="262" y="184">all allowed</text>
<text class="s ac" x="16" y="208">mask_stride = k + 1 = 3 rows per request (k = 2)</text>
<text class="s m" x="16" y="228">then grammar.rollback(n): back to committed state</text>
<line class="gr" x1="16" y1="244" x2="484" y2="244"/>
<text class="s" x="16" y="266">unpack one word: bit t = token t</text>
<text class="s m" x="132" y="286" text-anchor="middle">t=0</text>
<rect class="bx" x="110" y="294" width="42" height="24" rx="3"/><text class="mono s" x="132" y="311" text-anchor="middle">1</text>
<rect class="bxo" x="110" y="326" width="42" height="24" rx="3"/><text class="s" x="132" y="343" text-anchor="middle">keep</text>
<text class="s m" x="176" y="286" text-anchor="middle">t=1</text>
<rect class="bx" x="154" y="294" width="42" height="24" rx="3"/><text class="mono s" x="176" y="311" text-anchor="middle">0</text>
<rect class="bxw" x="154" y="326" width="42" height="24" rx="3"/><text class="s wa" x="176" y="343" text-anchor="middle">−∞</text>
<text class="s m" x="220" y="286" text-anchor="middle">t=2</text>
<rect class="bx" x="198" y="294" width="42" height="24" rx="3"/><text class="mono s" x="220" y="311" text-anchor="middle">1</text>
<rect class="bxo" x="198" y="326" width="42" height="24" rx="3"/><text class="s" x="220" y="343" text-anchor="middle">keep</text>
<text class="s m" x="264" y="286" text-anchor="middle">t=3</text>
<rect class="bx" x="242" y="294" width="42" height="24" rx="3"/><text class="mono s" x="264" y="311" text-anchor="middle">1</text>
<rect class="bxo" x="242" y="326" width="42" height="24" rx="3"/><text class="s" x="264" y="343" text-anchor="middle">keep</text>
<text class="s m" x="308" y="286" text-anchor="middle">t=4</text>
<rect class="bx" x="286" y="294" width="42" height="24" rx="3"/><text class="mono s" x="308" y="311" text-anchor="middle">0</text>
<rect class="bxw" x="286" y="326" width="42" height="24" rx="3"/><text class="s wa" x="308" y="343" text-anchor="middle">−∞</text>
<text class="s m" x="352" y="286" text-anchor="middle">t=5</text>
<rect class="bx" x="330" y="294" width="42" height="24" rx="3"/><text class="mono s" x="352" y="311" text-anchor="middle">0</text>
<rect class="bxw" x="330" y="326" width="42" height="24" rx="3"/><text class="s wa" x="352" y="343" text-anchor="middle">−∞</text>
<text class="s m" x="396" y="286" text-anchor="middle">t=6</text>
<rect class="bx" x="374" y="294" width="42" height="24" rx="3"/><text class="mono s" x="396" y="311" text-anchor="middle">1</text>
<rect class="bxo" x="374" y="326" width="42" height="24" rx="3"/><text class="s" x="396" y="343" text-anchor="middle">keep</text>
<text class="s m" x="440" y="286" text-anchor="middle">t=7</text>
<rect class="bx" x="418" y="294" width="42" height="24" rx="3"/><text class="mono s" x="440" y="311" text-anchor="middle">0</text>
<rect class="bxw" x="418" y="326" width="42" height="24" rx="3"/><text class="s wa" x="440" y="343" text-anchor="middle">−∞</text>
<text class="s" x="16" y="311">bit</text><text class="s" x="16" y="343">logit</text>
<text class="s mono ac" x="16" y="374">_apply_grammar_bitmask_kernel</text>
</svg>
<figcaption>Each request gets one mask row per draft position plus the bonus row. On the GPU, every 0 bit turns its token's logit into −∞.</figcaption>
</figure>

For large non-speculative batches (more than 128 grammar requests), fill runs in parallel in batches of 16 on `executor_for_fillmask`.

Reasoning models: with a reasoning parser and `enable_in_reasoning=False`, rows inside the reasoning part are not constrained. Only the implicit reasoning-end tokens may be masked there (`_masked_reasoning_ends()`).

#### 4.4 Bitmask apply (GPU)

`StructuredOutputsWorker.apply_grammar_bitmask()` (`vllm/v1/worker/gpu/structured_outputs.py`) maps each bitmask row to a logits row: `req_idx * mask_stride + position`. It copies the mask over UVA. `_apply_grammar_bitmask_kernel` (adapted from xgrammar) unpacks 32 bits per word and writes `-inf` where the bit is 0. It skips positions beyond the request's real `cu_num_logits` (adaptive verification can trim them).

The mask is applied before the sampler. So penalties, temperature and filters only see legal tokens. Custom processors must not re-inflate a masked token (the interface docstring says so).

#### 4.5 Advance and trim

After sampling, `Scheduler.update_from_output()` calls `StructuredOutputManager.accept_tokens(request, new_token_ids)`. This advances the grammar by the accepted tokens. If the grammar rejects them (should not happen), the request ends with `FINISHED_ERROR`.

When new draft tokens arrive, `Scheduler.update_draft_token_ids()` calls `trim_spec_tokens()`. It removes `-1` padding and cuts drafts after the first grammar-invalid token (plus one). So the target never verifies a draft that cannot be legal.

### 5. Speculative decoding

#### 5.1 The idea

Decoding one token per forward pass wastes GPU compute, because decode is memory-bound. Speculative decoding uses a cheap **drafter** to guess k tokens. The **target** model runs once on `[last_token, d1, …, dk]`. This gives k+1 logits rows. **Rejection sampling** keeps the longest acceptable prefix and then samples one more token. So one target pass can emit from 1 to k+1 tokens.

For the "standard" method, the output distribution is exactly the target's distribution. The drafter only changes speed.

```mermaid
flowchart LR
    accTitle: 5.1 The idea
    accDescr: Flowchart: step N: target forward on last + k drafts; k+1 logits rows per request; Sampler.apply_sampling_params() on all rows; _compute_local_logits_stats_kernel; ...
    A["step N: target forward on last + k drafts"] --> B["k+1 logits rows per request"]
    B --> C["Sampler.apply_sampling_params() on all rows"]
    C --> D["_compute_local_logits_stats_kernel"]
    D --> E["_rejection_kernel: accept test per draft"]
    E --> F["_resample_kernel: residual or bonus"]
    F --> G["_insert_resampled_kernel"]
    G --> H["sampled[req, 0..n], num_sampled = accepted + 1"]
    H --> I["postprocess_sampled()"]
    I --> J["speculator.prepare_propose()"]
    J --> K["speculator.propose(): k new drafts"]
    K --> L["req_states.draft_tokens"]
    L --> M["DraftTokensHandler to scheduler"]
    M --> A
```

#### 5.2 Configuration and speculator selection

`SpeculativeConfig` (`vllm/config/speculative.py`) is set with `--speculative-config` (`-sc`). Main fields: `method`, `model`, `num_speculative_tokens`, `draft_sample_method`, `rejection_sample_method`, and method options.

`SpeculativeMethod` lists: `ngram`, `draft_model`, `dfly`, `suffix`, EAGLE types (`eagle`, `eagle3`, `extract_hidden_states`, the MTP model types, DFlash types), GPU n-gram types, DSpark types, `single_forward`, `double_forward`.

Each method has a `SpeculatorConfig` subclass (`speculator_config.py` and each method folder). It gives `base_method`, the fully qualified `speculator_class`, and capability flags such as `uses_target_hidden_states`, `parallel_drafting`, `one_token_draft_decodes`, `supports_watermarking`. `init_speculator()` (`spec_decode/__init__.py`) resolves `speculator_class` by name and checks it is a `BaseSpeculator` subclass.

Speculator families at this commit:

| Family | Class | How it drafts |
|---|---|---|
| EAGLE / EAGLE3 | `EagleSpeculator` → `TargetDependentARSpeculator` | Small head reads target hidden states (EAGLE3: several layers combined). One prefill pass, then k-1 one-token decodes. |
| MTP | `MTPSpeculator`, `MultiModuleMTPSpeculator`, `Gemma4Speculator` | MTP layers shipped with the model. Same AR loop. |
| Draft model | `StandaloneARSpeculator` | A separate small LM with its own KV cache. |
| N-gram | `NgramGPUSpeculator` | Find the longest, rightmost earlier match of the last n tokens; copy the tokens after it. |
| Suffix | `SuffixSpeculator` | Longest suffix match in the request plus a GPU corpus of finished responses. |
| Parallel | `DFlashSpeculator`, `DFlash2Speculator`, `DSparkSpeculator`, `DSpineSpeculator`, `LiLiCorrSpeculator`, `XPressSpeculator` | Draft a whole block of tokens in one forward pass. |
| Single/double forward | config in `single_forward/config.py` | The target drafts from a mask canvas; no draft model. |
| Extract hidden states | `ExtractHiddenStatesSpeculator` | Not real speculation; caches hidden states with always-accepted drafts. |

#### 5.3 Proposing (drafter side)

The model runner calls, after verification:
1. `DraftModelSpeculator.prepare_propose()`. It feeds the verdict to the acceptance estimator (`observe_verification()`), prepares draft watermarking, and reassigns draft-logits rows.
2. `speculator.propose(input_batch, attn_metadata, slot_mappings, hidden_states, aux_hidden_states, num_sampled, num_rejected, last_sampled, next_prefill_tokens, draft_temperature, seeds, ...)`.

For EAGLE-style drafters, `TargetDependentARSpeculator.propose()`:
- Combines aux hidden states for EAGLE3 (`combine_hidden_states`).
- Builds draft inputs with `prepare_prefill_inputs()` (Triton). It keeps the same token layout as the target batch, including rejected positions. So it can reuse the target's attention metadata and needs no CPU sync to know how many tokens were rejected.
- Runs a draft "prefill" over that layout (or replays a FULL CUDA graph). This yields draft token 1.
- Runs `_run_multi_step_decode()` for draft tokens 2..k. Each step is a one-token decode. `AutoRegressiveSpeculator._multi_step_decode()` loops `step = 1 .. k-1` and replays a decode CUDA graph if it can.

Each draft token comes from `DraftModelSpeculator.sample_draft()`:
- `draft_sample_method="greedy"` (default): `greedy_argmax(logits)`, or a vocab-parallel local argmax if `use_local_argmax_reduction`. No draft logits are kept. The draft distribution `q` is then one-hot.
- `draft_sample_method="probabilistic"`: `gumbel_sample(..., is_drafting=True, logits_cache=draft_logits.values, logits_cache_col=draft_step)`. The kernel writes the **pre-temperature** draft logits into `DraftLogitsCache` and samples with the draft temperature and the salted noise stream.

The draft temperature is `SamplingStates.draft_temperature`. It equals the target temperature, or `draft_temperature_scale * T` (minimum 0.01) if the scale is set.

The new drafts go to `req_states.draft_tokens[idx_mapping]`. `DraftTokensHandler.set_draft_tokens()` copies them to the host asynchronously. The engine later calls `take_draft_token_ids()`, and the scheduler stores them in `request.spec_token_ids` for the next step.

#### 5.4 Verifying (target side): `RejectionSampler.__call__()`

1. `gather_draft_sampled()` reads, for every logits row, the token that was fed at that row (`input_ids[logits_indices]`) and its position. Row j+1 of a request holds draft token j. Draft rows of a request that is still in prefill become `-1` (placeholders, always rejected).
2. `_verify_in_chunks()` splits the batch so the FP32 logits buffer stays under `MAX_CHUNK_BYTES = 1 GiB`. It never splits a request.
3. For each chunk, `_verify()`:
   - Calls `Sampler.apply_sampling_params()` on all k+1 rows. So the target distribution `p` includes bias, penalties (with draft tokens counted), bad words, temperature, min-p, top-k and top-p.
   - Calls `rejection_sample()` with the processed target logits, the draft logits cache (or `None`), the draft tokens, seeds, temperatures and the method flags.
4. It builds logprobs for all accepted rows with `compute_topk_scores()`.
5. `get_num_sampled_and_rejected()` (`input_batch.py`) computes `num_sampled` and `num_rejected` per request.

#### 5.5 Inside `rejection_sample()` (`rejection_sampler_utils.py`)

**Step A: statistics.** `_compute_local_logits_stats_kernel` splits the vocab into blocks of 8192. For each row and block, it stores the local argmax, the local max and the local sum of exp. It does the same for draft logits (divided by draft temperature). Later kernels combine these into a global argmax or a global log-sum-exp. This avoids writing full softmax tensors.

**Step B: accept loop.** `_rejection_kernel` runs one program per request. It walks draft positions `i = 0 .. k-1`:
- `u = tl_rand32(seed, pos)`: a uniform number from the request seed and the row position.
- **Greedy target** (T = 0): accept if `draft == argmax(p)`. On rejection, it writes the target argmax directly, so no resample is needed.
- **Standard (Leviathan et al.)**: accept if `log p(x) > log u + log q(x)`. This is the same as `u < p(x) / q(x)`, so the accept probability is `min(1, p(x)/q(x))`. With a one-hot (greedy) draft, `log q(x) = 0`. Then the test is `u < p(x)`.
- **Synthetic**: accept if `u < rate[i]`, with conditional rates from `synthetic_acceptance_rates`. For benchmarks only; it is not lossless.
- **Block (Sun et al., 2024)**: verifies the drafts jointly. It uses a running joint ratio from `_compute_cumulative_log_p_kernel` and a residual mass from `_compute_local_residual_mass_kernel`. It accepts the longest `i` where `u <= h_i`.
- **FLy**: a lossy option. After a rejection at a high-entropy row, it may defer the rejection if the next `fly_window_size` drafts are accepted natively.

The loop stops at the first rejection. It writes accepted drafts to `sampled[req, i]` and the accepted length to `rejected_steps[req]`. It also stores the target and draft log-sum-exp at the rejected row.

**Step C: resample.** `_resample_kernel` runs one program per (request, vocab block) at row `accepted_length`:
- If that row is the **bonus** row (all k drafts accepted), or the draft is a `-1` placeholder: sample from `p` itself.
- With full draft logits: sample from the residual `r(x) = max(p(x) - q(x), 0)` (normalized). In log space the code computes `log p(x) + log1p(-q(x)/p(x))` where `q < p`, else `-inf`.
- With a one-hot draft: the residual is `p` with the rejected token set to `-inf`.
- Greedy rows that were rejected need nothing; the argmax is already stored.
- The draw uses the same seeded Gumbel-max as normal sampling (`_seeded_resample_argmax()`), with the target noise stream. If many vocab blocks are fully masked by top-k/top-p, `SKIP_MASKED_BLOCKS` skips them.

**Step D: insert.** `_insert_resampled_kernel` writes the resampled token at `sampled[req, accepted_length]` and sets `num_sampled = accepted_length + 1`.

<figure class="dg">
<svg viewBox="0 0 500 386" role="img" aria-label="Worked example with k equal 3. The target runs once on the last token and drafts d1 to d3, giving logits rows p0 to p3. d1 and d2 are accepted, d3 is rejected, so a token r is resampled from the residual at row 2. Output is d1, d2, r: num_sampled 3, num_rejected 1."><title>Worked example with k equal 3. The target runs once on the last token and drafts d1 to d3, giving logits rows p0 to p3. d1 and d2 are accepted, d3 is rejected, so a token r is resampled from the residual at row 2. Output is d1, d2, r: num_sampled 3, num_rejected 1.</title><desc>Row i of the target logits judges draft i+1. The loop stops at the first rejection and resamples one token there, so a step always emits accepted + 1 tokens.</desc>
<defs><marker id="vl09ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="45" y="20" width="90" height="30" rx="5"/><text class="mono" x="90" y="40" text-anchor="middle">last</text>
<path class="ln" d="M90,50 V70" marker-end="url(#vl09ea)"/>
<rect class="bxa" x="145" y="20" width="90" height="30" rx="5"/><text class="mono" x="190" y="40" text-anchor="middle">d1</text>
<path class="ln" d="M190,50 V70" marker-end="url(#vl09ea)"/>
<rect class="bxa" x="245" y="20" width="90" height="30" rx="5"/><text class="mono" x="290" y="40" text-anchor="middle">d2</text>
<path class="ln" d="M290,50 V70" marker-end="url(#vl09ea)"/>
<rect class="bxa" x="345" y="20" width="90" height="30" rx="5"/><text class="mono" x="390" y="40" text-anchor="middle">d3</text>
<path class="ln" d="M390,50 V70" marker-end="url(#vl09ea)"/>
<rect class="bx" x="45" y="72" width="390" height="30" rx="5"/><text x="240" y="92" text-anchor="middle">target forward: one pass</text>
<path class="ln" d="M90,102 V122" marker-end="url(#vl09ea)"/>
<rect class="bx" x="45" y="124" width="90" height="30" rx="5"/><text class="mono" x="90" y="144" text-anchor="middle">p₀</text>
<path class="ln" d="M190,102 V122" marker-end="url(#vl09ea)"/>
<rect class="bx" x="145" y="124" width="90" height="30" rx="5"/><text class="mono" x="190" y="144" text-anchor="middle">p₁</text>
<path class="ln" d="M290,102 V122" marker-end="url(#vl09ea)"/>
<rect class="bx" x="245" y="124" width="90" height="30" rx="5"/><text class="mono" x="290" y="144" text-anchor="middle">p₂</text>
<path class="ln" d="M390,102 V122" marker-end="url(#vl09ea)"/>
<rect class="bx" x="345" y="124" width="90" height="30" rx="5"/><text class="mono" x="390" y="144" text-anchor="middle">p₃</text>
<path class="ln" d="M90,154 V174" marker-end="url(#vl09ea)"/>
<rect class="bxo" x="45" y="176" width="90" height="30" rx="5"/><text class="s" x="90" y="196" text-anchor="middle">d1: accept</text>
<path class="ln" d="M190,154 V174" marker-end="url(#vl09ea)"/>
<rect class="bxo" x="145" y="176" width="90" height="30" rx="5"/><text class="s" x="190" y="196" text-anchor="middle">d2: accept</text>
<path class="ln" d="M290,154 V174" marker-end="url(#vl09ea)"/>
<rect class="bxw" x="245" y="176" width="90" height="30" rx="5"/><text class="s wa" x="290" y="196" text-anchor="middle">d3: reject</text>
<path class="ln" d="M390,154 V174" marker-end="url(#vl09ea)"/>
<rect class="bx dash" x="345" y="176" width="90" height="30" rx="5"/><text class="s m" x="390" y="196" text-anchor="middle">not used</text>
<path class="ln" d="M90,206 V226" marker-end="url(#vl09ea)"/>
<rect class="bxo" x="45" y="228" width="90" height="30" rx="5"/><text class="mono" x="90" y="248" text-anchor="middle">d1</text>
<path class="ln" d="M190,206 V226" marker-end="url(#vl09ea)"/>
<rect class="bxo" x="145" y="228" width="90" height="30" rx="5"/><text class="mono" x="190" y="248" text-anchor="middle">d2</text>
<path class="ln" d="M290,206 V226" marker-end="url(#vl09ea)"/>
<rect class="bxa" x="245" y="228" width="90" height="30" rx="5"/><text class="mono" x="290" y="248" text-anchor="middle">r</text>
<text class="s m" x="444" y="40">input</text>
<text class="s m" x="444" y="144">logits</text>
<text class="s m" x="444" y="196">test</text>
<text class="s m" x="444" y="248">output</text>
<text class="s ac" x="290" y="280" text-anchor="middle">r from max(p₂ − q₂, 0)</text>
<text class="s" x="45" y="310">num_sampled = 2 accepted + 1 = 3</text>
<text class="s" x="45" y="328">num_rejected = 1</text>
<text class="s m" x="45" y="352">all 3 accepted → 4th token sampled from p₃</text>
<text class="s m" x="45" y="372">accept test per draft x: u &lt; p(x) / q(x)</text>
</svg>
<figcaption>Row i of the target logits judges draft i+1. The loop stops at the first rejection and resamples one token there, so a step always emits accepted + 1 tokens.</figcaption>
</figure>

Why this is lossless: a token x comes out at a position either by being accepted (probability `q(x) * min(1, p(x)/q(x)) = min(q(x), p(x))`) or by being resampled after a rejection (probability `(1 - Σ min(q, p)) * r(x)`). The sum is exactly `p(x)`.

<figure class="dg">
<svg viewBox="0 0 500 352" role="img" aria-label="Bar chart with four tokens A to D. Target p is 0.5, 0.3, 0.2, 0 and draft q is 0.2, 0.6, 0.1, 0.1. The output bars stack the accepted part min of p and q with the resampled part 0.4 times r, and each stack equals p."><title>Bar chart with four tokens A to D. Target p is 0.5, 0.3, 0.2, 0 and draft q is 0.2, 0.6, 0.1, 0.1. The output bars stack the accepted part min of p and q with the resampled part 0.4 times r, and each stack equals p.</title><desc>Accepted mass plus resampled mass rebuilds the target exactly, whatever the draft proposes.</desc>
<text class="h" x="20" y="24">draft q vs target p</text><text class="h" x="276" y="24">output = p</text>
<rect class="bxa" x="28" y="85" width="20" height="125"/>
<text class="s" x="38" y="81" text-anchor="middle">0.5</text>
<rect class="bx" x="52" y="160" width="20" height="50"/>
<text class="s" x="62" y="156" text-anchor="middle">0.2</text>
<text class="s" x="50" y="228" text-anchor="middle">A</text>
<rect class="bxa" x="82" y="135" width="20" height="75"/>
<text class="s" x="92" y="131" text-anchor="middle">0.3</text>
<rect class="bx" x="106" y="60" width="20" height="150"/>
<text class="s" x="116" y="56" text-anchor="middle">0.6</text>
<text class="s" x="104" y="228" text-anchor="middle">B</text>
<rect class="bxa" x="136" y="160" width="20" height="50"/>
<text class="s" x="146" y="156" text-anchor="middle">0.2</text>
<rect class="bx" x="160" y="185" width="20" height="25"/>
<text class="s" x="170" y="181" text-anchor="middle">0.1</text>
<text class="s" x="158" y="228" text-anchor="middle">C</text>
<rect class="bx" x="214" y="185" width="20" height="25"/>
<text class="s" x="224" y="181" text-anchor="middle">0.1</text>
<text class="s" x="212" y="228" text-anchor="middle">D</text>
<rect class="bxo" x="285" y="160" width="30" height="50"/>
<rect class="bxa" x="285" y="85" width="30" height="75"/>
<text class="s" x="300" y="81" text-anchor="middle">0.5</text>
<text class="s" x="300" y="228" text-anchor="middle">A</text>
<rect class="bxo" x="339" y="135" width="30" height="75"/>
<text class="s" x="354" y="131" text-anchor="middle">0.3</text>
<text class="s" x="354" y="228" text-anchor="middle">B</text>
<rect class="bxo" x="393" y="185" width="30" height="25"/>
<rect class="bxa" x="393" y="160" width="30" height="25"/>
<text class="s" x="408" y="156" text-anchor="middle">0.2</text>
<text class="s" x="408" y="228" text-anchor="middle">C</text>
<text class="s" x="462" y="206" text-anchor="middle">0</text>
<text class="s" x="462" y="228" text-anchor="middle">D</text>
<line class="gr" x1="20" y1="210" x2="240" y2="210"/><line class="gr" x1="276" y1="210" x2="486" y2="210"/>
<rect class="bxa" x="20" y="242" width="12" height="12"/><text class="s" x="38" y="253">target p</text>
<rect class="bx" x="120" y="242" width="12" height="12"/><text class="s" x="138" y="253">draft q</text>
<rect class="bxo" x="276" y="242" width="12" height="12"/><text class="s" x="294" y="253">accepted min(p,q)</text>
<rect class="bxa" x="276" y="262" width="12" height="12"/><text class="s" x="294" y="273">resampled 0.4·r</text>
<text class="s" x="20" y="302">reject chance = 1 − Σ min(p,q) = 1 − 0.6 = 0.4</text>
<text class="s" x="20" y="322">r = max(p − q, 0) / 0.4 = (0.75, 0, 0.25, 0)</text>
<text class="s ok" x="20" y="342">accepted + 0.4·r = (0.5, 0.3, 0.2, 0) = p</text>
</svg>
<figcaption>Accepted mass plus resampled mass rebuilds the target exactly, whatever the draft proposes.</figcaption>
</figure>

#### 5.6 Adaptive verification and acceptance estimation

`AdaptiveVerificationManager` (`adaptive_verification.py`, "for DSpark") decides how many draft tokens to verify per step. It is enabled by `enable_adaptive_verification` (only for `method="dspark"` per the config docstring).

- It profiles draft and verify cost at startup (`batches_to_profile()`, `set_initial_cost_curves()`), into cost tables.
- Each step, `record_confidences()` stores per-position confidence of the drafts.
- `get_num_tokens()` scores every (request, step) slot by survival probability: the running product of confidences. It sorts the scores and picks the draft budget that maximizes `expected accepted tokens / (draft cost + verify cost)`. Rank 0 broadcasts the budget so all TP ranks agree.
- `compact_batch()` and `reallocate_drafts()` trim the batch to that budget. `assign_draft_token_budget()` admits the globally best slots; they are always a prefix per request.

Confidence comes from the draft checkpoint's confidence head, or from `OnlineAcceptanceEstimator` (`acceptance_estimator.py`) when `use_confidence_head=False` or no head exists. The estimator is a small logistic model per position. Its feature is the log-odds of the draft probability. `step()` adds the target's verdicts into IRLS (iteratively reweighted least squares) accumulators. Every `REFIT_INTERVAL = 100` steps it runs a damped Newton refit. `predict()` runs inside the draft CUDA graph.

#### 5.7 Dynamic k and metrics

- `num_speculative_tokens_per_batch_size` sets k by batch size, as `(start, end, k)` ranges. `validate_and_normalize_dynamic_sd_schedule()` and `build_dynamic_sd_schedule_lookup()` (`vllm/v1/spec_decode/dynamic/utils.py`) parse it.
- `SpecDecodingStats` (`vllm/v1/spec_decode/metrics.py`) counts drafts, draft tokens, verified tokens and accepted tokens, overall and per position. The scheduler fills it with `observe_draft_stats_per_req()`. `SpecDecodingLogging` logs acceptance rate and mean acceptance length. `SpecDecodingProm` exports Prometheus counters.

### 6. Watermarking (short)

If `--watermark-config` is set, the model runner builds `GPUWatermarkSampler` (`vllm/v1/watermarking/gpu_sampler.py`) instead of `Sampler`. It replaces the Gumbel noise with a keyed pseudo-random function (Philox, `vllm/v1/watermarking/prfs/philox.py`) of the previous `context_width` tokens. A detector (`GumbelWatermarkDetector` in `gumbel.py`) can later test text with the same key. Greedy requests (T = 0) cannot be watermarked and use normal greedy sampling. `SamplingParams.watermarking=False` turns it off per request. Repeated contexts can be skipped (`deduplicate_contexts`). Draft-side watermarking (`vllm/v1/watermarking/spec_decode.py`) and the rejection sampler's `WATERMARK` path keep the keyed draw consistent under speculative decoding.

## Key data structures

**`SamplingParams` (`vllm/sampling_params.py`), sampling-related fields**

| Field | Default | Meaning |
|---|---|---|
| `n` | 1 | Number of outputs per prompt. |
| `temperature` | 1.0 | Divides logits. 0 (or < 1e-5) = greedy. |
| `top_p` | 1.0 | Nucleus mass to keep, in (0, 1]. |
| `top_k` | 0 | Keep k best tokens. 0 or -1 = all. |
| `min_p` | 0.0 | Drop tokens with `p < min_p * p_max`. |
| `seed` | None | Per-request seed for the counter-based RNG. |
| `presence_penalty` | 0.0 | Subtract once if token appeared in output. |
| `frequency_penalty` | 0.0 | Subtract `count` times. |
| `repetition_penalty` | 1.0 | Scale logits of tokens seen in prompt or output. |
| `logit_bias` | None | `{token_id: bias}` added to logits. |
| `allowed_token_ids` | None | Only these tokens may be sampled. |
| `bad_words` | None | Strings whose last token is blocked when the prefix matches. |
| `min_tokens` | 0 | Block stop tokens until this many tokens are generated. |
| `max_tokens` | 16 | Max generated tokens. |
| `stop`, `stop_token_ids`, `ignore_eos` | – | Stop conditions (checked outside the sampler; stop ids also feed min_tokens). |
| `logprobs` | None | Top-N logprobs per output token; -1 = whole vocab. |
| `logprob_token_ids` | None | Logprobs for these specific token ids. |
| `prompt_logprobs`, `prompt_logprob_token_ids`, `prompt_logprob_start` | None | Logprobs for prompt positions. |
| `flat_logprobs` | False | Return `FlatLogprobs` containers. |
| `structured_outputs` | None | `StructuredOutputsParams` (json, regex, choice, grammar, json_object, structural_tag). |
| `thinking_token_budget` | None | Max reasoning tokens before forcing the end marker. |
| `watermarking` | None | Per-request watermark on/off (None = on). |
| `trace_decode_token_ids` | None | Forced token trace (debug / RL). |
| `extra_args` | None | Free args for custom processors. |
| `repetition_detection` | None | Stop early on repeated n-gram patterns. |

Derived: `sampling_type` property (`GREEDY`, `RANDOM`, `RANDOM_SEED`), `all_stop_token_ids`, `bad_words_token_ids`.

**`SamplingStates` (`vllm/v1/worker/gpu/sample/states.py`)**

| Field | Shape / type | Meaning |
|---|---|---|
| `temperature` | `UvaBackedTensor[max_num_reqs]` f32 | Target temperature per slot. |
| `draft_temperature` | same, or alias of `temperature` | Draft temperature (scaled if `draft_temperature_scale`). |
| `top_k`, `top_p`, `min_p` | `UvaBackedTensor[max_num_reqs]` | Filters per slot. |
| `seeds` | `UvaBackedTensor[max_num_reqs]` i64 | RNG seed per slot. |
| `seeds_set` | numpy bool | User gave the seed explicitly. |
| `num_logprobs` | numpy i32 | -1 = none. |

**`Sampler` (`sampler.py`)**

| Field | Meaning |
|---|---|
| `logits_processors` | `[LogitBiasState, PenaltiesState, BadWordsState, *custom]`, in pipeline order. |
| `thinking_budget_state`, `trace_replay_state`, `logprob_token_ids_state` | Extra stages. |
| `needs_logits_processing`, `may_mask_logits` | Host flags per slot, to skip work. |
| `use_flashinfer`, `use_xpu_sampler` | Fused sampler available. |
| `logprobs_mode` | Source of logprobs. |

**`SamplerOutput` (`output.py`)**

| Field | Shape | Meaning |
|---|---|---|
| `sampled_token_ids` | `[num_reqs, 1]` or `[num_reqs, k+1]` | Tokens. |
| `logprobs_tensors` | `LogprobsTensors` or None | Ids, scores, ranks. |
| `num_sampled` | `[num_reqs]` | Tokens emitted this step (0 for mid-prefill). |
| `num_rejected` | `[num_reqs]` | Rejected draft count. |
| `num_nans` | optional | NaN count in raw logits. |
| `sampling_mask_tensors` | optional | Kept support set. |

**Structured output**

| Class | Main fields / methods |
|---|---|
| `StructuredOutputManager` | `backends`, `executor` (compile pool), `executor_for_fillmask`, `_grammar_bitmask`, `reasoner_cls`; `grammar_init()`, `grammar_bitmask()`, `accept_tokens()`, `trim_spec_tokens()`. |
| `StructuredOutputRequest` | `grammar` (Future or grammar), `structured_output_key = (StructuredOutputOptions, spec)`, `reasoner`, `reasoning_ended`. |
| `StructuredOutputGrammar` | `accept_tokens`, `validate_tokens`, `rollback`, `fill_bitmask`, `is_terminated`, `reset`. |
| `GrammarOutput` | `structured_output_request_ids`, `grammar_bitmask` (numpy int32). |
| `StructuredOutputsWorker` | `mask_stride`, UVA pools for indices and bitmask; `apply_grammar_bitmask()`. |

**Speculative decoding**

| Class | Main fields / methods |
|---|---|
| `SpeculativeConfig` | `method`, `model`, `num_speculative_tokens`, `draft_sample_method`, `rejection_sample_method`, `draft_temperature_scale`, `prompt_lookup_min/max`, `enable_adaptive_verification`, `num_speculative_tokens_per_batch_size`, `speculator_config`. |
| `BaseSpeculator` | `num_query_per_req`, `draft_logits`; `propose()`, `capture()`, `add_request()`, `on_requests_finished()`. |
| `DraftModelSpeculator` | `draft_tokens [max_reqs, k]`, `draft_token_confidence_probs`, `draft_logits`, `acceptance_estimator`, `draft_watermarker`; `sample_draft()`, `prepare_propose()`. |
| `DraftLogitsCache` | `values [rows, k, V]` (pre-temperature), `row_mapping` (for batch sharding). |
| `RejectionSampler` | `sampler`, `num_speculative_steps`, `use_block_verification`, `fly_window_size`, `synthetic_conditional_rates`. |
| `SpecDecodingStats` | `num_drafts`, `num_draft_tokens`, `num_accepted_tokens`, per-position lists. |

## Pseudocode

**Sampler (simplified from `Sampler.sample()` and `apply_sampling_params()`):**

```python
# Simplified. One row per request (no spec decode). Shapes: logits [B, V].
def sample(logits, rows):               # rows[i] = request slot of row i
    if not any(needs_processing[rows]):
        x = logits
    else:
        x = logits.float().contiguous()
        for b, r in enumerate(rows):
            if allowed[r]:   keep = x[b, allowed[r]]; x[b] = -inf; x[b, allowed[r]] = keep
            x[b, bias_ids[r]] += bias_vals[r]
            if pos[b] + 1 < prompt_len[r] + min_tokens[r]:
                x[b, stop_ids[r]] = -inf
            seen = prompt_mask[r] | (out_counts[r] > 0)
            rp = torch.where(seen, rep_pen[r], 1.0)
            x[b] = torch.where(x[b] > 0, x[b] / rp, x[b] * rp)
            x[b] -= freq_pen[r] * out_counts[r] + pres_pen[r] * (out_counts[r] > 0)
            for word in bad_words[r]:
                if history_ends_with(r, word[:-1]): x[b, word[-1]] = -inf
        for proc in custom_processors: x = proc.apply(x, ctx)
        thinking_budget_force(x)
        T = temperature[rows]
        x = torch.where((T > 0)[:, None], x / T.clamp(min=1e-2)[:, None], x)
        m = x.max(-1, keepdim=True).values
        x[x < m + torch.log(min_p[rows])[:, None]] = -inf
        x = apply_top_k_top_p(x, top_k[rows], top_p[rows])
    # Seeded Gumbel-max: noise depends only on (seed, position, token id).
    u = murmur3_uniform(seed[rows][:, None], pos[:, None], torch.arange(V))
    g = -torch.log(-torch.log(u))
    noisy = torch.where((T == 0)[:, None], x, x + g)
    return noisy.argmax(-1)
```

**Rejection sampling (simplified from `rejection_sample()`):**

```python
# Simplified, one request. p_logits: [k+1, V] processed target logits.
# drafts: [k] draft tokens. q_logits: [k, V] draft logits or None (one-hot).
def verify(p_logits, drafts, q_logits, seed, pos, T, T_draft):
    out = []
    for i, x in enumerate(drafts):
        if x < 0:                              # placeholder: always reject
            break
        p = torch.softmax(p_logits[i], -1)
        if T == 0:                             # greedy target
            if x != p.argmax(): out.append(int(p.argmax())); return out
            out.append(x); continue
        q = torch.softmax(q_logits[i] / T_draft, -1) if q_logits is not None \
            else F.one_hot(torch.tensor(x), p.numel()).float()
        u = uniform(seed, pos[i])              # counter-based, reproducible
        if u * q[x] < p[x]:                    # accept with prob min(1, p/q)
            out.append(x); continue
        r = (p - q).clamp(min=0)               # residual distribution
        out.append(gumbel_argmax(torch.log(r), seed, pos[i]))
        return out                             # stop at first rejection
    # All drafts accepted: sample a bonus token from the last row.
    out.append(gumbel_argmax(p_logits[len(drafts)], seed, pos[len(drafts)]))
    return out                                 # len(out) = num_sampled
```

**Grammar bitmask with draft tokens (simplified from `StructuredOutputManager.grammar_bitmask()`):**

```python
# Simplified. One request, stride = k + 1 rows.
def fill_rows(grammar, drafts, bitmask, base):
    advanced, dead = 0, False
    for i, tok in enumerate(drafts + [-1]):    # last row = bonus position
        if dead:
            bitmask[base + i] = ALL_ALLOWED; continue
        grammar.fill_bitmask(bitmask, base + i)
        if tok == -1 or not grammar.accept_tokens(req_id, [tok]):
            dead = True                        # later rows get rejected anyway
        else:
            advanced += 1
    grammar.rollback(advanced)                 # back to committed state
```

## Knobs

| Knob | Where read | Effect |
|---|---|---|
| `SamplingParams` fields | `Sampler.add_request()` and processors | Per-request sampling behaviour (see table above). |
| `--logprobs-mode` (`ModelConfig.logprobs_mode`) | `Sampler`, `PromptLogprobsWorker` | raw vs processed, logprobs vs logits. |
| `ModelConfig.use_fp64_gumbel` | `Sampler`, `DraftModelSpeculator` | 64-bit Gumbel noise. Disables the XPU fused sampler. |
| `ModelConfig.enable_trace_replay` | `Sampler` | Enables `TraceReplayState`. |
| `ModelConfig.return_sampling_mask` | `Sampler` | Export kept token set; disables fused samplers. |
| `ModelConfig.masked_token_ids` | `GPUModelRunner.sample()` | Tokens always set to `-inf`. |
| `--logits-processors` (`ModelConfig.logits_processors`) | `build_custom_logits_processors()` | Custom V2 processors (plus entry-point plugins). |
| `--enable-batch-sharded-sampling` | `batch_sharded_sampling_enabled()` | Sample per TP rank on a batch shard. |
| `VLLM_USE_FLASHINFER_SAMPLER` | `flashinfer_sampler_supported()` | Allow the FlashInfer fused top-k/top-p sampler. |
| `VLLM_COMPUTE_NANS_IN_LOGITS` | `Sampler.__init__()` | Count NaNs in logits. |
| `VLLM_MAX_NUM_BAD_WORDS`, `VLLM_MAX_BAD_WORDS_TOTAL_TOKENS` | `SamplingParams`, `BadWordsState` | Bad-word table sizes (128, 1024). |
| `VLLM_BATCH_INVARIANT` | `SamplingParams.__post_init__()`, `compute_token_logprobs()` | Warns on unseeded random sampling; forces FP32 contiguous logprob input. |
| `--structured-outputs-config` (`StructuredOutputsConfig`) | `StructuredOutputManager`, `SamplingParams` | `backend` (auto/xgrammar/guidance/outlines), `disable_any_whitespace`, `disable_additional_properties`, `reasoning_parser`, `enable_in_reasoning`. |
| `VLLM_XGRAMMAR_CACHE_MB` | `XgrammarBackend._create_compiler()` | `cache_limit_bytes` of the xgrammar `GrammarCompiler`, default 512 MB. |
| `--speculative-config` (`SpeculativeConfig`) | `init_speculator()`, `RejectionSampler`, scheduler | `method`, `model`, `num_speculative_tokens`, `draft_sample_method` (greedy/probabilistic), `rejection_sample_method` (standard/synthetic/block/fly), `draft_temperature_scale`, `prompt_lookup_min/max`, `use_local_argmax_reduction`, `enable_adaptive_verification`, `use_confidence_head`, `synthetic_acceptance_rates/length`, `fly_window_size`, `fly_entropy_threshold`, `fly_entropy_top_k`, `num_speculative_tokens_per_batch_size`, `prefill_context_kv_only`, `prefill_skip_draft_verification`, `suffix_decoding_*`. |
| `--watermark-config` | model runner, `GPUWatermarkSampler` | Keyed Gumbel watermark. |

## How it connects

- **From the scheduler (section on scheduling):** `SchedulerOutput` gives the scheduled requests and `scheduled_spec_decode_tokens`. `Scheduler.get_grammar_bitmask()` gives `GrammarOutput`. New requests carry `SamplingParams` in `NewRequestData`, which the model runner passes to `Sampler.add_request()` and `speculator.add_request()`.
- **From the model runner / model:** hidden states, `compute_logits` or `compute_logits_local`, the `InputBatch` row layout, and `RequestState` token history (`all_token_ids`, `prompt_len`, `prefill_len`, `total_len`).
- **To the model runner:** `SamplerOutput`. `postprocess_sampled()` writes the tokens into `RequestState` and updates penalty counts. `AsyncOutput` copies tokens and logprobs to the host.
- **To the speculator and back:** the target hidden states (and aux hidden states for EAGLE3) go to `propose()`. Drafts go to `req_states.draft_tokens` and through `DraftTokensHandler` to the scheduler. The next step's batch contains them as extra query tokens.
- **To the scheduler:** `Scheduler.update_from_output()` uses `num_sampled`/`num_rejected` to advance `num_computed_tokens`, calls `StructuredOutputManager.accept_tokens()`, checks stop conditions, and records `SpecDecodingStats`. `Scheduler.update_draft_token_ids()` calls `trim_spec_tokens()`.
- **To the frontend (output processing):** `LogprobsTensors` become `LogprobsLists`; `LogprobsProcessor` in `vllm/v1/engine/logprobs.py` builds user-facing logprobs.
- **KV cache:** draft models with their own KV cache get layers from the KV cache config; rejected positions are overwritten later because the token history only advances by `num_sampled`.

## Not confirmed

- The exact internal behaviour of `ThinkingBudgetState` kernels (marker cache logic) was read at the interface level only, not line by line.
- The internals of the parallel drafters (DFlash, DFlash2, DSpark, DSpine, LiLiCorr, XPress, DFly) and the single/double-forward canvas drafting were read only from docstrings and configs.
- The `SuffixSpeculator` corpus hashing details and the `batch_shard.py` all-to-all packing were read only at a high level.
- The scheduler-side handling of `num_rejected` and stop checks belongs to the scheduler section and was only spot-checked here.
- The statement that adaptive verification works only for `method="dspark"` comes from the `SpeculativeConfig` docstring; the enforcing check was not located (not confirmed).
