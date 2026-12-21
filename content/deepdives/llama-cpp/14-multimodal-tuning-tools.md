# 14. Multimodal Input, Tuning Tools, Adapters, Speculative Decoding and Benchmarks

> Scope: libmtmd in tools/mtmd, the CLIP stub in src/models/clip.cpp, the Metal kernel tuner in tools/tuning, fine-tuning in examples/training, LoRA and control-vector adapters, speculative decoding in common/speculative.*, the benchmark tools llama-bench, perplexity and batched-bench, and the small tools tokenize, completion, fit-params, cvector-generator, rpc and tts, plus examples/, pocs/ and tests/. Source: llama.cpp commit 6a72ead.

## In one picture

This part is the layer around the core model. Four groups live here:

- **Media in.** `libmtmd` turns an image or an audio clip into embedding rows, and puts those rows into a llama.cpp batch.
- **Weights on top.** Adapters add small extra weights (LoRA) or a per-layer vector (control vector) to the normal graph.
- **Tokens ahead.** Speculative decoding drafts several tokens and lets the target model check them in one pass.
- **Measurement.** Benchmark and helper tools run the same public API and report numbers.

The tuning folder is the odd one. It does not train a model. It tunes a Metal kernel.

```mermaid
flowchart LR
    A["prompt with media"] --> B["mtmd_tokenize"]
    B --> C["text chunks"]
    B --> D["image or audio chunks"]
    D --> E["mtmd_batch_encode"]
    E --> F["mtmd_graph builder"]
    F --> G["encoder embeddings"]
    G --> H["llama_batch_ext_add_embd_tensor"]
    C --> I["llama_process"]
    H --> I
    I --> J["target model"]
    K["LoRA adapter"] --> L["build_lora_mm"]
    M["control vector"] --> N["cvec apply_to"]
    L --> J
    N --> J
    O["common_speculative_draft"] --> P["draft tokens"]
    P --> J
    Q["llama-bench"] --> R["timing"]
    S["perplexity"] --> T["PPL and KL"]
    U["batched-bench"] --> V["PP and TG speed"]
```

## What this part does

`libmtmd` is the multimodal runtime. It reads an `mmproj` file (a separate GGUF that holds the vision or audio encoder), preprocesses media, and runs the encoder. Then it hands the embeddings to the text model. `README-dev.md` in `tools/mtmd` says it started as a wrapper around `libllava` and `clip.cpp`, and that `clip.cpp` was later split into `mtmd-model`, `mtmd-subcontext` and `mtmd-graph`.

Adapters change the model without changing the model file. A LoRA adapter is a set of low-rank matrix pairs. A control vector is one vector per layer. Both are loaded at run time and applied inside the graph.

Speculative decoding speeds up generation. A drafter proposes tokens. The target model verifies them. Accepted tokens are nearly free.

The benchmark tools measure speed, perplexity or batch scaling. The small tools inspect tokens, run a chat, choose memory-fit parameters, build control vectors, serve devices over RPC, or speak text.

## File map

| Path | Size | What it holds |
|---|---|---|
| `tools/mtmd/mtmd.h` | public header | The `libmtmd` API: `mtmd_init_from_file`, bitmap, chunks, tokenize, encode, batch. |
| `tools/mtmd/mtmd.cpp` | core | Public entry points, tokenizer, projector choice, encode and batch transfer. |
| `tools/mtmd/mtmd-model.cpp` | core | `mtmd_model` loading, hparams, tensors, output-token geometry. |
| `tools/mtmd/mtmd-subcontext.cpp` | core | Backends, compute buffers, `encode`, `warmup`. |
| `tools/mtmd/mtmd-graph.cpp` | core | `mtmd_graph` base helpers and `mtmd_get_graph_builder`. |
| `tools/mtmd/mtmd-image.cpp` | core | Image preprocessors. |
| `tools/mtmd/mtmd-audio.cpp` | core | Log-mel and audio helpers. |
| `tools/mtmd/mtmd-helper.cpp` | public helper | File loading, chunk evaluation, non-causal scope. |
| `tools/mtmd/mtmd-helper-gen.cpp` | public helper | Audio generation (TTS). |
| `tools/mtmd/models/` | 76 `.cpp` files | One graph builder per model family, plus `models.h`. |
| `src/models/clip.cpp` | 18 lines | Quant-only stub for the `clip` architecture. |
| `tools/tuning/main.cpp` | 139 lines | `ggml-metal-tuning` entry, `k_tuners[]`. |
| `tools/tuning/fa-vec.cpp` | 641 lines | The FA-vec sweep. |
| `examples/training/finetune.cpp` | example | Full-weight fine-tuning. |
| `src/llama-adapter.h` / `.cpp` | core | `llama_adapter_lora`, `llama_adapter_cvec`. |
| `src/llama-graph.cpp` | core | `build_lora_mm`, where a LoRA delta is added. |
| `common/speculative.h` / `.cpp` | common | Speculative driver and all implementations. |
| `common/ngram-map.h` / `.cpp` | common | N-gram to m-gram map. |
| `common/ngram-mod.h` / `.cpp` | common | Modulo n-gram lookup. |
| `common/ngram-cache.h` / `.cpp` | common | Static and dynamic lookup cache. |
| `tools/llama-bench/llama-bench.cpp` | tool | Timing benchmark. |
| `tools/perplexity/perplexity.cpp` | tool | PPL, KL divergence, HellaSwag, WinoGrande, multiple choice. |
| `tools/batched-bench/batched-bench.cpp` | tool | Batch scaling benchmark. |
| `tools/tokenize/tokenize.cpp` | tool | Tokenizer inspector. |
| `tools/completion/completion.cpp` | tool | Interactive completion demo. |
| `tools/fit-params/fit-params.cpp` | tool | Memory-fit parameter chooser. |
| `tools/cvector-generator/cvector-generator.cpp` | tool | Control vector builder. |
| `tools/rpc/rpc-server.cpp` | tool | RPC backend server. |
| `tools/tts/tts.cpp` | tool | Text-to-speech through mtmd. |
| `examples/` | 31 entries | Small programs and demos. |
| `pocs/` | `vdot` | Vector dot product proofs of concept. |
| `tests/` | many files | Unit and integration tests. |

`tools/mtmd/*.cpp`, `tools/mtmd/*.h` and `tools/mtmd/models/*.cpp` together are 51,570 lines at this commit. The mmproj format is large because it covers many model families.

## How it works, step by step

```mermaid
flowchart TD
    A["mtmd_tokenize"] --> B["split on media marker"]
    B --> C["text chunk"]
    B --> D["media chunk"]
    D --> E["image or audio preprocessor"]
    E --> F["mtmd_image_f32 entries"]
    F --> G["mtmd_batch_encode"]
    G --> H["subcontext encode"]
    H --> I["encoder graph"]
    I --> J["embedding rows"]
    J --> K["mtmd_batch_transfer_output"]
    K --> L["embd tensor in llama batch"]
    L --> M{"encoder and decoder?"}
    M -->|yes| N["llama_process ENCODE"]
    M -->|no| O["scope_non_causal"]
    O --> P["llama_process DECODE"]
    C --> P
    P --> Q["logits"]
    N --> Q
```

### How mtmd loads a vision or audio encoder

`mtmd_init_from_file` (declared in `mtmd.h`) takes the mmproj path, the text model and `mtmd_context_params`. It returns an `mtmd_context`.

`mtmd_context` is the public handle. It keeps one subcontext per modality. `mtmd_support_vision` returns `ctx->ctx_v != nullptr`, and `mtmd_support_audio` returns `ctx->ctx_a != nullptr` (`mtmd.cpp`, around line 5076).

Loading reads GGUF metadata keys that still carry the old `clip.` prefix (`mtmd-impl.h`:35-88): `clip.projector_type`, `clip.has_vision_encoder`, `clip.has_audio_encoder`, `clip.has_gen_audio_encoder`, `clip.%s.embedding_length`, `clip.%s.block_count`, `clip.%s.projection_dim`. `README-dev.md` explains the reason: only the GGUF format keeps the `clip.` name, for compatibility with existing mmproj files.

`mtmd_model` (`mtmd-model.h`:1276) holds the weights and hparams of one modality. Its fields include `projector_type proj_type`, `mtmd_hparams hparams`, and the tensors. `mtmd_hparams` (`mtmd-model.h`:73) holds the numbers read from the file, for example `n_mel_bins`, `preproc_tile_size`, `preproc_min_tiles`, `preproc_max_tiles`.

`mtmd_subcontext` (`mtmd-subcontext.h`:220) holds the backends and the compute buffers. It exposes `encode(mtmd_subctx_encode_params *)` (:237), `warmup(const mtmd_image_f32_batch &)` (:240), `encode_image(...)` (:243) and `encode_batch(...)` (:244). The warmup runs dummy graphs first, so later encodes reuse the reserved buffers.

The graph builder is chosen by `mtmd_get_graph_builder` (`mtmd-graph.cpp`:749). It switches on `ctx->model.proj_type`. For example, GEMMA3, IDEFICS3, COHERE2V, LFM2, D1OMNI_V, JANUS_PRO and PHI4 all use `mtmd_graph_siglip`; GEMMA3NV uses `mtmd_graph_mobilenetv5`; GEMMA4V uses `mtmd_graph_gemma4v`; GEMMA4UV uses `mtmd_graph_gemma4uv` (`mtmd-graph.cpp`:754-776).

`mtmd_graph` is the base class in `models/models.h`. A subclass overrides `build()` and returns a `ggml_cgraph *`. Some subclasses also override `build_mm(w, x)` or `support_batch()`, as `mtmd_graph_gemma4v` does.

Audio is symmetric. `mtmd_audio_mel` (`mtmd-audio.h`) holds a log-mel spectrogram, a 2-D signal representation often used by speech models. `mtmd_audio_cache` holds sin/cos tables, a Hann window and mel filter banks. The audio encoder is another projector type and another graph builder.

### How media becomes embeddings and enters a batch

**Tokenize.** `mtmd_tokenize` (`mtmd.cpp`:2641) builds an `mtmd_tokenizer` (`mtmd.cpp`:1777). It splits the prompt on the media marker, `<__media__>` by default (`mtmd_default_marker`). Text becomes TEXT chunks. Each bitmap becomes an IMAGE or AUDIO chunk.

**Preprocess.** The tokenizer picks an `mtmd_image_preprocessor` subclass. `mtmd-image.h` declares the base class (:30) and subclasses such as `mtmd_image_preprocessor_llava_uhd` (:67), `_fixed_size` (:132), `_dyn_size` (:140), `_qwen3vl` (:155), `_deepseek4v` (:189) and `_minicpmv` (:214). The choice is made in `mtmd.cpp` around lines 1074-1169. The result is `mtmd_image_preproc_out` (`mtmd-image.h`:11): a list of `mtmd_image_f32` entries, an optional downscaled `overview`, and `grid_x` / `grid_y`.

**Encode.** `mtmd_batch_encode` (`mtmd.cpp`:5026) calls `mtmd_batch_encode_impl` (:4970), which calls `mtmd_encode_chunk_impl` (:2855). The subcontext runs the encoder graph and writes an `mtmd_output` (`mtmd-subcontext.h`:157).

**Transfer.** `mtmd_batch_transfer_output` (`mtmd.cpp`:2974) takes the output tensor and calls `llama_batch_ext_add_embd_tensor` (`src/llama-batch.cpp`:1625). That function checks that the source is a contiguous F32 matrix with width `n_embd_inp`. It copies the rows into the batch embedding tensor, and adds one token per row with `has_embd = true` (`llama-batch.cpp`:1626-1672). Look carefully: the batch keeps the same row indices, including gaps for text tokens (:1656-1667).

**Positions.** After the copy, `mtmd_batch_transfer_output` sets one position per token. For M-RoPE models (multi-dimensional rotary position) it sets four values `{t, y, x, z}` from `mtmd_image_tokens_get_decoder_pos`. Otherwise it sets `{p, p, p, p}` (`mtmd.cpp`:2999-3012).

**Decode.** `mtmd_helper_eval_chunks` (`mtmd-helper.cpp`:312) loops over chunks and calls `mtmd_helper_eval_chunk_single`. A text chunk is added token by token with `llama_batch_ext_add_token`. A media chunk is encoded first. Then `mtmd_helper_decode_batch_chunk` copies its embeddings and calls `llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch)`.

**Non-causal attention.** Some encoders must see the whole image at once. `mtmd_decode_use_non_causal` (`mtmd.cpp`:5049) returns true for GEMMA3, GEMMA4UV, SENSENOVA_U1 and DEEPSEEK4V, and for GEMMA4V unless `n_embd` is 1536 or 2560. `mtmd-helper.cpp` wraps the decode in a `scope_non_causal` object, which turns causal masking off for that call.

**Encoder-decoder.** If the model has both an encoder and a decoder, the media embeddings go to cross attention. The helper calls `llama_process` with `LLAMA_PROCESS_TYPE_ENCODE`, and it does not advance `n_past` (`mtmd-helper.cpp`, around lines 197-208).

### The model family registry and src/models/clip.cpp

`src/models/clip.cpp` is 18 lines. It defines `llama_model_clip::load_arch_hparams`, `load_arch_tensors` and `build_arch_graph`. Each one aborts with `GGML_ABORT`. The messages say "CLIP is a quant-only stub", and the last one says "CLIP has no inference graph via llama_model dispatch; runtime lives in tools/mtmd". The file comment gives the purpose: "Stub to allow llama-quantize to open mmproj GGUFs".

So the real registry is not in `clip.cpp`. It is three things in mtmd:

1. The `projector_type` enum in `mtmd-impl.h`. It has 106 entries, including `PROJECTOR_TYPE_MLP`, many model-specific values, and `PROJECTOR_TYPE_UNKNOWN` at the end.
2. `PROJECTOR_TYPE_NAMES`, a map from type to string. It has 104 entries, so two enum values have no name entry.
3. `mtmd_get_graph_builder` (`mtmd-graph.cpp`:749) plus the per-family builders in `tools/mtmd/models/`.

`clip.cpp` only keeps the GGUF architecture name `clip` loadable, so `llama-quantize` can process an mmproj file. The `clip.` metadata prefix also remains for compatibility.

### Adapters: control vectors and LoRA

There are two adapter kinds.

**Control vector (cvec).** `llama_adapter_cvec` (`src/llama-adapter.h`:17) stores one tensor per layer (`tensors`), a `layer_start` and a `layer_end`, plus contexts and buffers. `apply_to(ctx, cur, il)` adds the vector of layer `il` to the current tensor. `llama_set_adapter_cvec(ctx, data, len, n_embd, il_start, il_end)` (declared in `include/llama.h`) installs it on a context.

**LoRA.** LoRA means "low-rank adaptation": two small matrices replace a large weight update.

- A LoRA file is a GGUF with low-rank pairs. `llama_adapter_lora_init(model, path)` (`llama.h`:729) loads it.
- `llama_adapter_lora` (`llama-adapter.h`:63) holds `model`, `ab_map`, `ctxs`, `bufs`, `alpha`, `gguf_kv` and `alora_invocation_tokens`. `ab_map` maps a tensor name to a `llama_adapter_lora_weight`.
- `llama_adapter_lora_weight` (:48) holds `a` and `b`. `get_scale(alpha, adapter_scale)` returns `adapter_scale * alpha / rank` when `alpha` is non-zero, and `adapter_scale` otherwise. `rank` is `b->ne[0]` (:53-57).
- `llama_set_adapters_lora(ctx, adapters, n_adapters, scales)` (`llama.h`:767) sets adapters on a context. `src/llama-context.cpp`:5312 is the wrapper that calls `ctx->set_adapters_lora(...)`.
- At graph build time, `llm_graph_context::build_lora_mm(w, cur)` (`src/llama-graph.cpp`:1919) first computes the normal result `res = ggml_mul_mat_ext(ctx0, w, cur_mm, ...)`. Then it loops over the active adapters. For each one it gets `lw = lora.first->get_weight(w)` and computes the scale. Next it computes `ab_cur = ggml_mul_mat(ctx0, lw->b, ggml_mul_mat(ctx0, lw->a, cur))`, scales it, and adds it: `res = ggml_add(ctx0, res, ab_cur)` (:1932-1948).

So a LoRA is not a separate model. It is an extra term added to each matrix multiply. Several adapters can be active at once, each with its own scale.

The singular name `llama_set_adapter_lora` is not in this commit. The API is plural: `llama_set_adapters_lora`.

### tools/tuning is a kernel tuner, not fine-tuning

This folder name misleads. `tools/tuning` does not train or fine-tune a model. `main.cpp` prints: "offline kernel tuner for the Metal backend: sweeps a kernel's config grid and prints pasteable table rows for the machine it runs on. never a pass/fail test."

`main.cpp` registers exactly one tuner: `k_tuners[] = { { "fa-vec", tuner_fa_vec_run } }`. The build target is `ggml-metal-tuning` (`tools/tuning/README.md`). A non-zero exit code means bad arguments or a wrong environment (no Metal device, missing proc bridges). It never means a slow kernel.

### fa-vec, step by step

`fa-vec` tunes the flash-attention vector kernel. It sweeps two numbers, `Q` and `NE`, for each combination of KV-cache dtype, head size, KV depth and batch width (README table). The README grid is 6 dtypes x 10 head sizes x 4 KV depths x 9 batch widths.

`tools/tuning/fa-vec.cpp` (641 lines) works like this:

- `fa_shape` (:23) describes one test shape.
- `fa_build_graph` (:33) mirrors `test_flash_attn_ext::build_graph` for the subset the tuner sweeps: mask true, no sinks, F32 precision, `type_K == type_V`, no permute.
- `fa_op_flops` (:65) computes the work, so the tuner can report throughput.
- `fa_init_uniform` (:70), `fa_init_kq_mask` (:108) and `fa_init_tensors` (:159) fill inputs with seeded random data. The mask is f16, with about 20% of blocks set to -INF or zero. The -INF blocks drive the kernel's skip path, so they matter for timing, not only for numerics.
- `fa_cell_seed` (:151) mixes the base seed with the shape, so each cell is repeatable.
- `fa_procs` (:180) holds backend function pointers, and `fa_resolve_procs` (:191) gets them from the device.
- `fa_cand` (:217), `fa_point` (:221) and `fa_build_cands` (:227) build the candidate list.
- `tuner_fa_vec_run` (:245) runs the sweep and prints the rows.

The rows are pasted into `fa_vec_tuned_table` in `ggml/src/ggml-metal/ggml-metal-tuning.cpp` (:79). Each entry is a key `{family, dtype, ...}` plus a value `{Q, NE}`. At run time `find_cfg` looks up the table. If there is no match, the code falls back to `baseline` (:1163-1172).

The README describes the scoring rules: min-max regret, an aggregate benefit gate, a short-KV drop, pointwise compression, and a no-harm rule. A config represents a bucket only if it is no slower than the baseline at every point in that bucket. Rows are keyed by Apple GPU family, not by SKU, so the SKU token must be retagged. Long sweeps can overheat the GPU, so the tuner re-measures an anchor config every four candidates, discards drifted measurements, and cools down with exponential backoff.

### Real fine-tuning in examples/training

The real training example is `examples/training/finetune.cpp`. It updates the full weights. It does not use LoRA.

The flow is:

1. Parse the common parameters. Force `load_mode = none`, so the weights are writable. Force the K and V cache to F32, because `OUT_PROD` has no f16 support (near the top of `main` in `finetune.cpp`).
2. Load the model and context with `common_init_from_params`.
3. Tokenize `params.prompt`, then build a dataset: `common_opt_dataset_init(ctx, tokens, llama_n_ctx(ctx) / 2)` (:61-62).
4. Fill `llama_opt_params` with `param_filter = llama_opt_param_filter_all` (all weights trainable), `get_opt_pars = common_opt_lr_pars`, and `optimizer_type = params.optimizer` (:69-76).
5. Call `llama_opt_init(ctx, model, lopt_params)` (:77).
6. For each epoch, call `llama_opt_epoch(ctx, dataset, result_train, result_eval, idata_split, ...)` (:85).
7. Save with `llama_model_save_to_file(model, params.out_file.c_str())` (:95).

The dataset comes from `common_opt_dataset_init` (`common/common.cpp`:2593). It makes an I32 dataset with `ne_datapoint = llama_n_ctx(ctx)` and `ndata = (tokens.size() - ne_datapoint - 1) / stride`. For each item it copies `tokens[i*stride ...]` as data, and the same window shifted by one token as labels.

The optimizer defaults to AdamW. `common_params::optimizer` is `GGML_OPT_OPTIMIZER_TYPE_ADAMW` (`common/common.h`:662). The learning-rate settings are in `lr_opt` (:468): `lr0 = 1e-5`, `lr_min = -1`, `decay_epochs = -1`, `wd = 0`, `epochs = 2`. `common_opt_lr_pars` (`common.cpp`:2610) converts them into `ggml_opt_optimizer_params` for each epoch.

`examples/training/README.md` warns that fine-tuning is WIP. It works for FP32 models and limited hardware. Stories 260K and LLaMA 3.2 1B fit in 24 GB. Flash attention is disabled during training, because `FLASH_ATTN_EXT` has no backward pass.

### Speculative decoding

The idea: a cheap drafter proposes several tokens, and the target model checks them in one pass. Accepted tokens cost almost nothing. The first rejected token is replaced by the target's own choice.

The types are in `common_speculative_type` (`common/common.h`:181-196). There are 12 working types plus NONE and COUNT:

| Family | Types |
|---|---|
| Draft model | `draft-simple`, `draft-eagle3`, `draft-mtp`, `draft-dflash`, `draft-dspark`, `draft-dflash2`, `draft-lilicorr` |
| Self-speculation | `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache` |

A draft model is a second, smaller model. `common_params_speculative_draft` (`common.h`:350) holds `n_max = 3`, `n_min = 0`, `p_split = 0.1`, `p_min = 0`, `backend_sampling`, `probabilistic`, and `mparams` for the draft model. Self-speculation needs no second model. It searches the token history for repeated patterns (n-grams).

All implementations derive from `common_speculative_impl` in `common/speculative.cpp`:
`draft_simple` (:221), `draft_eagle3` (:517), `draft_dflash` (:985), `draft_dspark` (:1419), `draft_dflash2` (:1688), `draft_lilicorr` (:1851), `draft_mtp` (:1982), `ngram_simple` (:2515), `ngram_map_k` (:2560), `ngram_mod` (:2614), `ngram_cache` (:2789).
`ngram-map-k4v` reuses `common_speculative_impl_ngram_map_k`, but with `key_only = false` and four values (`speculative.cpp`:3501-3502).

The driver is in `common/speculative.h`:

- `common_speculative_init(params, n_seq)` (:52).
- `common_speculative_begin(spec, seq_id, prompt)` (:87) resets the state of one sequence.
- `common_speculative_process(spec, batch)` (:90) feeds a batch to each implementation.
- `common_speculative_draft(spec)` (:93) fills the `result` of each draft-params entry.
- `common_speculative_accept(spec, seq_id, n_accepted)` (:96) records how many were accepted.

`common_speculative_draft` (`speculative.cpp`:3622) chains the implementations. The `drafting` flag in `common_speculative_draft_params` (`speculative.h`:56-82) marks which sequences still need a draft. After the first successful draft, the flag is cleared, so later implementations skip that sequence. `common_speculative_accept` (:3712) stores per-position counts in `impl->n_acc_tokens_per_pos`.

The n-gram map is `common_ngram_map` (`common/ngram-map.h`:61). It maps key n-grams to up to four m-grams (`COMMON_NGRAM_MAX_VALUES`, :39). Each key has `key_idx`, `stat_idx`, `key_num` and `values[4]` (:52-58). Each value has `value_idx`, `value_num` and `n_accepted` (:45-49). The optional `key_map` is a hash table with `COMMON_NGRAM_HASH_MAP_SIZE` = 262144 entries (:42, :93). The functions are `common_ngram_map_begin` (:100), `common_ngram_map_draft` (:109) and `common_ngram_map_accept` (:115).

Lookahead is separate. There is no lookahead type in `common_speculative_type`, and no lookahead implementation in `common/speculative.cpp` at this commit. Lookahead decoding is the demo `examples/lookahead/lookahead.cpp`. Its README links the lmsys blog post and PR 4207.

### Benchmark tools

**llama-bench** (`tools/llama-bench/llama-bench.cpp`):

- Parameters are in `cmd_params` (:335). `get_cmd_params_instances` (:1294) expands them into `cmd_params_instance` (:1182). Each instance becomes a `test` (:1445) with `n_prompt`, `n_gen`, `n_batch`, `n_threads` and `samples_ns`.
- `test_prompt` (:2139) feeds `n_prompt` tokens in batches of `n_batch`. The tokens are random, except the first BOS token (:2152-2155). So it measures speed, not quality.
- `test_gen` (:2169) adds one token at a time and decodes.
- A warmup runs first, unless `--no-warmup` is given. Then each rep is timed and pushed into `t.samples_ns` (:2501).
- `ctx_state` (:2133) holds a saved context state and a depth. It lets a test start with a pre-filled KV cache, so generation speed can be measured at a given context depth.
- Printers: `csv_printer` (:1715), `json_printer` (:1770), `jsonl_printer` (:1803), `markdown_printer` (:1821), `sql_printer` (:2094).

**perplexity** (`tools/perplexity/perplexity.cpp`):

- `perplexity` (:442) tokenizes the file and cuts it into `n_ctx` windows. It scores only the last half of each window (`first = n_ctx/2`, :540), so every scored token has context before it. The result is `exp(nll)`.
- `perplexity_v2` (:296) uses `--ppl-stride` and slides the window, so more tokens are scored.
- `kl_divergence` (:1675) compares a quantized model with a base model. It reports mean PPL(Q), PPL(base), the ratio and the difference, each with an uncertainty.
- It also has `hellaswag_score` (:726), `winogrande_score` (:1082) and `multiple_choice_score` (:1386).

**batched-bench** (`tools/batched-bench/batched-bench.cpp`, entry `llama_batched_bench`):

- It sweeps prompt sizes `-npp`, generation sizes `-ntg`, and parallel batch counts `-npl`.
- With `-pps` the prompt is shared by all batches. Without it, each batch has its own prompt.
- It reports PP tokens per batch, TG tokens per batch, B batches, the needed N_KV, T_PP and S_PP (prompt time and speed), and T_TG and S_TG (generation time and speed).

### Small tools

| Tool | Entry point | What it does |
|---|---|---|
| `tokenize` | `tools/tokenize/tokenize.cpp` | Prints token ids and pieces. Input from `-p`, `-f` or `--stdin`. `-f` is read verbatim, because a trailing newline is itself a token (see the `-f` handling in the source). Flags include `--ids` and `--show-count`. |
| `completion` | `llama_completion` (:86) | Interactive chat/completion demo. Globals `g_ctx`, `g_smpl`, `g_params` (:35-38); flags `is_interacting`, `need_insert_eot` (:38-39). |
| `fit-params` | `llama_fit_params` | Calls `common_fit_params` from `fit.h` to choose parameters that fit in memory, or prints them with `--fit-params-print`. |
| `cvector-generator` | `main` (:398) | Builds a control vector from positive and negative prompts. It collects per-layer differences, reduces them with PCA (`PCA::run_pca`, :500-504) or the mean method, then writes a GGUF with `export_gguf` (:357) and `gguf_write_to_file` (:372). |
| `rpc` | `tools/rpc/rpc-server.cpp` | Exposes backend devices over the network. Options `-H`, `-p` (default 50052), `-d` devices, `-c` cache, `-t` threads. The README marks it as a proof of concept. |
| `tts` | `tools/tts/tts.cpp` | Text-to-speech through libmtmd. It builds a prompt with `common_chat_get_tts_prompt`, maps words to sounds with `mtmd_gen_audio_g2p`, and runs `mtmd_helper::gen_audio` with speaker reference, language and sampling settings. The README says PR #26254 added it, and that it is model-agnostic. |

### examples, pocs and tests

`examples/` has 31 entries. The directories include `batched`, `embedding`, `lookahead`, `lookup`, `parallel`, `passkey`, `retrieval`, `simple`, `simple-chat`, `speculative`, `speculative-simple`, `training`, `diffusion`, `debug`, `eval-callback`, `gguf`, `gguf-hash`, `idle`, `llama.android`, `llama.swiftui`, `batched.swift`, `sycl`, `test-cmake`, `simple-cmake-pkg`, `model-conversion`, `convert-llama2c-to-ggml`, `deprecation-warning`, `gen-docs` and `llama-eval`. `CMakeLists.txt` adds them, and `convert_legacy_llama.py` is a Python converter.

`pocs/` has only `vdot`: `vdot.cpp` and `q8dot.cpp`. They compare a plain vector dot product with a quantized dot product.

`tests/` is the unit and integration suite. Relevant files here include `test-mtmd-impl.cpp`, `test-mtmd-model.cpp`, `test-mtmd-c-api.c`, `test-opt.cpp`, `test-speculative-rejection-sampling.cpp`, `test-rpc-multi-server.cpp`, `test-kv-cache.cpp`, `test-sampling.cpp`, `test-chat.cpp` and the tokenizer tests. There are also shell and Python scripts, such as `test-lora-conversion-inference.sh`, `test-quantize-be.sh` and `test-tokenizer-random.py`.

## Key data structures

### mtmd

| Struct | File | Important fields | Role |
|---|---|---|---|
| `mtmd_context` | `mtmd.cpp`:833, opaque in `mtmd.h` | `models`, `ctx_v`, `ctx_a`, `output`, `compute_mutex` | Public handle for one mmproj file. |
| `mtmd_model` | `mtmd-model.h`:1276 | `proj_type`, `hparams`, tensors | Weights and hparams of one modality. |
| `mtmd_hparams` | `mtmd-model.h`:73 | `n_mel_bins`, `preproc_*`, `image_max_pixels` | Numbers read from GGUF metadata. |
| `mtmd_subcontext` | `mtmd-subcontext.h`:220 | backends, buffers, `encode`, `warmup` | Compute for one modality. |
| `mtmd_output` | `mtmd-subcontext.h`:157 | tensor or host buffer | Encoder output rows. |
| `mtmd_image_f32` | `mtmd-impl.h`:891 | `nx_`, `ny_`, `buf`, `anyres`, `suffix_type` | One preprocessed image or audio input. |
| `mtmd_image_preproc_out` | `mtmd-image.h`:11 | `entries`, `overview`, `grid_x`, `grid_y` | Preprocessor result. |

### Adapters

| Struct | File | Important fields | Role |
|---|---|---|---|
| `llama_adapter_lora` | `llama-adapter.h`:63 | `ab_map`, `alpha`, `model`, `alora_invocation_tokens` | One loaded LoRA. |
| `llama_adapter_lora_weight` | `llama-adapter.h`:48 | `a`, `b` | Low-rank pair for one weight. |
| `llama_adapter_cvec` | `llama-adapter.h`:17 | `tensors`, `layer_start`, `layer_end` | Control vector per layer. |

### Speculative

| Struct | File | Important fields | Role |
|---|---|---|---|
| `common_ngram_map` | `ngram-map.h`:61 | `size_key`, `size_value`, `key_only`, `keys`, `min_hits`, `key_map` | History index for self-speculation. |
| `common_ngram_map_key` | `ngram-map.h`:52 | `key_idx`, `stat_idx`, `key_num`, `values[4]` | One repeated key n-gram. |
| `common_ngram_map_value` | `ngram-map.h`:45 | `value_idx`, `value_num`, `n_accepted` | One m-gram that followed the key. |
| `common_params_speculative` | `common.h`:403 | `types`, `draft`, `ngram_*` | All speculative settings. |
| `common_speculative_draft_params` | `speculative.h`:56 | `drafting`, `n_max`, `pos0`, `id_last`, `result` | Per-sequence draft request and result. |

### Benchmark

| Struct | File | Important fields | Role |
|---|---|---|---|
| `cmd_params` | `llama-bench.cpp`:335 | Model, batch, thread and test options | Parsed command line. |
| `test` | `llama-bench.cpp`:1445 | `n_prompt`, `n_gen`, `n_batch`, `samples_ns` | One benchmark case and its timings. |
| `ctx_state` | `llama-bench.cpp`:2133 | `depth`, `buf` | Saved KV state for depth tests. |

## Pseudocode

### Evaluate one media chunk

```cpp
// simplified from mtmd_helper_eval_chunk_single and mtmd_helper_decode_batch_chunk
int eval_chunk(mtmd_context * mctx, llama_context * lctx, chunk, n_past, seq_id) {
    if (chunk->type == TEXT) {
        for (token in chunk->tokens) {
            idx = llama_batch_ext_add_token(batch, seq_id, token);
            llama_batch_ext_set_pos(batch, idx, n_past++);
        }
        return llama_process(lctx, DECODE, batch);
    }

    batch = mtmd_batch_init(mctx);
    mtmd_batch_add_chunk(batch, chunk);
    mtmd_batch_encode(batch);                  // run the vision or audio graph

    n_batch = llama_n_batch(lctx);
    for (offset = 0; offset < chunk->n_tokens; offset += n_batch) {
        n = min(n_batch, chunk->n_tokens - offset);
        llama_batch_ext_clear(batch_text);
        mtmd_batch_transfer_output(batch, chunk, batch_text, seq_id, n_past, offset, n);
        scope_non_causal guard(lctx, mtmd_decode_use_non_causal(mctx, chunk));
        llama_process(lctx, DECODE, batch_text);
    }
    return 0;
}
```

### Copy encoder rows into a batch

```cpp
// simplified from llama_batch_ext_add_embd_tensor, src/llama-batch.cpp:1625
int add_embd_tensor(llama_batch_ext * batch, seq_id, const ggml_tensor * src,
                    int offset, int n_tokens) {
    if (src->type != GGML_TYPE_F32 || !ggml_is_matrix(src)) return -2;
    if (src->ne[0] != batch->n_embd_inp) return -2;
    if (batch->tokens.size() + n_tokens > batch->n_tokens_max) return -1;

    if (!batch->embd_tensor) {
        batch->embd_tensor = alloc_f32(batch->n_embd_inp, batch->n_tokens_max);
    }
    int first = batch->tokens.size();
    copy_embd_rows(src, offset, batch->embd_tensor, first, n_tokens);
    for (i = 0; i < n_tokens; i++) {
        idx = batch->add_token(seq_id);
        batch->tokens[idx].has_embd = true;
    }
    return first;
}
```

### Apply LoRA in a matrix multiply

```cpp
// simplified from llm_graph_context::build_lora_mm, src/llama-graph.cpp:1919
ggml_tensor * build_lora_mm(ggml_tensor * w, ggml_tensor * cur) {
    ggml_tensor * res = ggml_mul_mat_ext(ctx0, w, cur);

    for (auto & [adapter, adapter_scale] : *loras) {
        llama_adapter_lora_weight * lw = adapter->get_weight(w);
        if (lw == nullptr) continue;

        float scale = lw->get_scale(adapter->alpha, adapter_scale);
        ggml_tensor * delta = ggml_mul_mat(ctx0, lw->b,
                                        ggml_mul_mat(ctx0, lw->a, cur));
        delta = ggml_scale(ctx0, delta, scale);
        res = ggml_add(ctx0, res, delta);
    }
    return res;
}
```

### Draft from the n-gram map

```cpp
// simplified from common_ngram_map_draft, common/ngram-map.cpp
void ngram_map_draft(map, tokens, sampled, draft) {
    // find the key n-gram that ends with `sampled`
    key = find_key_ending_at(map, tokens, sampled);
    if (key == none) return;

    for (value in map.keys[key].values) {
        if (value.value_num < map.min_hits) continue;

        // copy up to size_value tokens that followed the key in history
        for (i = 0; i < map.size_value; i++) {
            draft.push_back(tokens[value.value_idx + map.size_key + i]);
        }
        map.last_draft_value_idx = value_slot;
        return;
    }
}
```

### Time one llama-bench case

```cpp
// simplified from the benchmark loop in tools/llama-bench/llama-bench.cpp
for (test t : tests) {
    ctx = new_context(t.model, t.n_batch, t.n_threads);

    for (depth : t.ctx_depths) {          // optional KV depth
        restore_state(ctx, depth);       // ctx_state: buf + depth
        if (!no_warmup) {
            test_prompt(ctx, t.n_prompt, t.n_batch, t.n_threads);
            test_gen(ctx, 1, t.n_threads);
        }
        for (rep = 0; rep < t.reps; rep++) {
            t0 = get_time_ns();
            if (t.n_prompt > 0) test_prompt(ctx, t.n_prompt, t.n_batch, t.n_threads);
            if (t.n_gen   > 0) test_gen(ctx, t.n_gen, t.n_threads);
            t.samples_ns.push_back(get_time_ns() - t0);
        }
    }
    print_avg_and_stdev(t);
}
```

## Knobs

| Flag | Tool | Effect |
|---|---|---|
| `--lora FNAME` | any common tool | Load one LoRA adapter. |
| `--lora-scaled FNAME:SCALE` | any common tool | Load a LoRA with an explicit scale. |
| `--lora-init-without-apply` | any common tool | Load but do not apply. |
| `--control-vector FNAME` | any common tool | Load one control vector. |
| `--control-vector-scaled FNAME:SCALE` | any common tool | Load a control vector with a scale. |
| `--control-vector-layer-range START END` | any common tool | Limit the layers that get the vector. |
| `--spec-type TYPE` | speculative tools | Select draft or n-gram types. |
| `--spec-draft-model FNAME` (`-md`) | speculative tools | Set the draft model. |
| `--spec-draft-n-max N` | speculative tools | Maximum draft length (`n_max`, default 3). |
| `--spec-draft-p-split P` / `--spec-draft-p-min P` | speculative tools | Split and minimum probabilities. |
| `--spec-ngram-map-k4v-size-m N` / `--spec-ngram-map-k4v-min-hits N` | speculative tools | M-gram length and minimum hits for the k4v map. |
| `--spec-ngram-mod-n-match N` | speculative tools | Match length for modulo n-gram drafting. |
| `-npp` / `-ntg` / `-npl` / `-pps` | batched-bench | Prompt size, generation size, parallel batches, shared prompt. |
| `--ppl-stride N` | perplexity | Stride for `perplexity_v2`. |
| `--fit-params-print` | fit-params | Print the chosen parameters instead of only applying them. |
| `--method mean` / `--pca-iter N` / `--pca-batch N` | cvector-generator | Reduction method and PCA settings. |
| `--tts-speaker-file FNAME` / `--tts-speaker-text TEXT` / `--tts-lang LANG` / `--output FNAME` | tts | Speaker reference, its transcript, language, output WAV. |
| `--dtype LIST` / `--dk LIST` / `--reps N` | tuning | Restrict the FA-vec grid and set repetitions. |

## How it connects

The media path and the text path meet in one place: the `llama_batch_ext`. `mtmd_batch_transfer_output` writes embedding rows into it, and text chunks write tokens into it. Both then call `llama_process`. This is why mtmd needs no special model code in `src/`.

Adapters do not change the batch. They change the graph. `build_lora_mm` is called from the model graph builders, so every matrix multiply can carry an extra LoRA term. A control vector is applied per layer through `apply_to`.

Speculative decoding sits one level above the model. `common_speculative_draft` fills token lists. The calling tool decodes the draft and the target, then calls `common_speculative_accept` with the number of accepted tokens. The next draft uses that number to update the n-gram statistics.

The benchmark tools use the same public API as the examples. `llama-bench` calls `llama_process` with random tokens. `perplexity` calls it with real text and reads the logits. `batched-bench` calls it with growing batches. None of them need a private entry point.

The tests close the loop. `tests/test-mtmd-impl.cpp` and `tests/test-mtmd-model.cpp` build small mmproj GGUFs with random weights, run each projector, and compare against the CPU output by NMSE. `tests/test-opt.cpp` covers the `ggml-opt` optimizer that `llama_opt_epoch` uses. `tests/test-speculative-rejection-sampling.cpp` checks that rejection sampling keeps the target distribution, whatever the draft distribution is.

## Not confirmed

- `llama_set_adapter_lora` (singular) does not exist at this commit; the plural `llama_set_adapters_lora` is the API. Any older document that uses the singular name is out of date.
- Lookahead has no entry in `common_speculative_type` and no implementation in `common/speculative.cpp`. Only the example `examples/lookahead` exists. Whether another tool exposes lookahead under a different name was not checked.
- The two `projector_type` enum values that have no entry in `PROJECTOR_TYPE_NAMES` were not identified one by one. Only the counts (106 enum values, 104 names) were checked.
- Per-file line counts for mtmd were not all verified. Only the total (51,570 lines across mtmd `.cpp`/`.h` and `models/*.cpp`) was measured.
- The FA-vec scoring rules (min-max regret, benefit gate, no-harm rule) are described from `tools/tuning/README.md`, not from a full read of the scoring code.
- The README claim that a full FA-vec sweep takes "a few hours" was not measured here.
- The purpose of every file in `examples/`, `pocs/` and `tests/` was not read. The lists come from directory listings at this commit.
