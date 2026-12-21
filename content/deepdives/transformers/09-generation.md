# 09. Generation: the generate() loop

> Scope: `src/transformers/generation/utils.py`, `src/transformers/generation/configuration_utils.py`, `src/transformers/generation/__init__.py`, with the docs `docs/source/en/generation_strategies.md` and `docs/source/en/generation_features.md` as maps. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    U["model.generate(...)"] --> CG{"custom_generate given?"}
    CG -- "str" --> HUB["load_custom_generate()"]
    CG -- "Callable" --> CALL["custom loop callable"]
    CG -- "no" --> PAGED{"cache_implementation is paged?"}
    PAGED -- "yes" --> GB["generate_batch() of ContinuousMixin"]
    PAGED -- "no" --> PREP["_prepare_generation_config()"]
    PREP --> MODE["get_generation_mode()"]
    MODE --> VAL["_validate_model_kwargs() and _validate_generation_mode()"]
    VAL --> INPUT["_prepare_model_inputs() and special tokens"]
    INPUT --> LEN["_prepare_generated_length()"]
    LEN --> CACHE["_prepare_cache_for_generation()"]
    CACHE --> PROC["_get_logits_processor() and _get_stopping_criteria()"]
    PROC --> DISPATCH{"generation mode"}
    DISPATCH -- "greedy or sample" --> S["_sample()"]
    DISPATCH -- "beam search or beam sample" --> B["_beam_search()"]
    DISPATCH -- "assisted" --> A["_assisted_decoding()"]
    DISPATCH -- "deprecated" --> R["Hub custom_generate repo"]
    S --> OUT["GenerateDecoderOnlyOutput or LongTensor"]
    B --> BOUT["GenerateBeamDecoderOnlyOutput"]
    A --> OUT
```

- `generate` is a thin dispatcher. It cleans up the arguments, then picks a decoding method.
- `GenerationConfig` holds every option. It is merged from defaults, the model file, and the call arguments.
- Three decoding loops do the real work: `_sample`, `_beam_search`, `_assisted_decoding`.
- A shared `_prefill` step runs the prompt once. Then each loop adds one or more tokens per pass.
- The cache, the logits processors and the stopping criteria are prepared before the loop, not inside it.

## What this part does

Generation means: run a model again and again, and let each output token become part of the next input. The model itself only maps a token sequence to logits (one score per vocabulary entry). Something has to pick a token, append it, update the attention mask and the cache, and decide when to stop. That "something" is `GenerationMixin` in `src/transformers/generation/utils.py`.

`GenerationMixin` is a mixin. A model class such as `LlamaForCausalLM` inherits from it, so the model gets a `generate` method without writing one. At this commit the class declaration is `class GenerationMixin(ContinuousMixin)` (`utils.py:525`). So every generative model also gets the continuous batching entry points from `ContinuousMixin`.

`GenerationConfig` in `src/transformers/generation/configuration_utils.py` is the companion data object. It is a plain Python class, not a model config, and it is serialized as `generation_config.json` next to the weights. It holds length limits, sampling flags, beam flags, cache options, output options, special tokens and assistant-model options. `generate` reads it, merges it with call kwargs, and passes it into the decoding loop.

What goes in: a prompt tensor (`input_ids`, `inputs_embeds`, `input_values`, `pixel_values`, ...), a `GenerationConfig`, and optional objects such as a `LogitsProcessorList`, a `StoppingCriteriaList`, a `streamer`, an `assistant_model` or a `cache`. What comes out: either a `torch.LongTensor` of token ids, or a `ModelOutput` subclass (`GenerateDecoderOnlyOutput`, `GenerateEncoderDecoderOutput`, `GenerateBeamDecoderOnlyOutput`, `GenerateBeamEncoderDecoderOutput`).

The real public entry points are:

- `model.generate(...)` (`GenerationMixin.generate`, `utils.py:2619`).
- `model.generate_batch(...)` (`ContinuousMixin.generate_batch`, `continuous_batching/continuous_api.py:1569`).
- `model.generation_config`, a `GenerationConfig` attribute set when the model is built.
- `GenerationConfig.from_pretrained(...)` and `GenerationConfig.from_model_config(...)`.

## File map

| path | what it does |
| --- | --- |
| `src/transformers/generation/utils.py` | `GenerationMixin`: `generate`, input preparation, length preparation, cache preparation, logits/stopping setup, `_sample`, `_beam_search`, `_assisted_decoding`, `_prefill`, the four `Generate*Output` classes, `StopCheck` and `DeferredStopCheck`. |
| `src/transformers/generation/configuration_utils.py` | `GenerationConfig`, `GenerationMode`, `CompileConfig`, `ContinuousBatchingConfig`, `WatermarkingConfig`, `SynthIDTextWatermarkingConfig`, `BaseWatermarkingConfig`. |
| `src/transformers/generation/__init__.py` | Lazy public exports of the package: config classes, streamers, logits processors, stopping criteria, candidate generators, continuous batching classes and `GenerationMixin`. |
| `docs/source/en/generation_strategies.md` | Guide to decoding strategies (greedy, sampling, beam) and `custom_generate`. A map, not code. |
| `docs/source/en/generation_features.md` | Short guide to streaming and watermarking. A map, not code. |
| `src/transformers/generation/logits_process.py` | Neighbour module, used here through `_get_logits_processor`. Holds `LogitsProcessorList` and all processors and warpers. |
| `src/transformers/generation/stopping_criteria.py` | Neighbour module, used here through `_get_stopping_criteria`. Holds `MaxLengthCriteria`, `EosTokenCriteria`, `StopStringCriteria`, `MaxTimeCriteria`, `ConfidenceCriteria`. |
| `src/transformers/generation/streamers.py` | Neighbour module. `BaseStreamer` is the interface `generate` calls with `put` and `end`. |
| `src/transformers/generation/candidate_generator.py` | Neighbour module for assisted decoding. Covered in §10. |
| `src/transformers/generation/continuous_batching/continuous_api.py` | Neighbour module. `ContinuousMixin` with `init_continuous_batching`, `continuous_batching_context_manager` and `generate_batch`. Continuous batching internals are in §10. |
| `src/transformers/generation/watermarking.py` | Neighbour module. Detectors for watermarking; the processors are built by the watermarking configs in `configuration_utils.py`. |

## How it works, step by step

### 1. The public method: `generate`

`GenerationMixin.generate` (`utils.py:2619`) is decorated with `@torch.no_grad()` and two `@deprecate_kwarg` calls that rename `past_key_values` and `cache_params` to `cache`. Its named arguments are `inputs`, `generation_config`, `logits_processor`, `stopping_criteria`, `prefix_allowed_tokens_fn`, `synced_gpus`, `assistant_model`, `streamer`, `negative_prompt_ids`, `negative_prompt_attention_mask`, `custom_generate` and `**kwargs`.

**Step 0.a, custom generation by name.** `trust_remote_code` is popped from kwargs. If `custom_generate` is a string, `generate` builds a dict of its own local arguments, drops `self`, `kwargs`, `trust_remote_code` and `custom_generate`, adds the remaining kwargs, loads the function with `self.load_custom_generate(...)` and returns `custom_generate_function(model=self, **generate_arguments)`. `load_custom_generate` (`utils.py:620`) looks for `custom_generate/generate.py` in a repo or local folder with `has_file`, checks `trust_remote_code` using `resolve_trust_remote_code`, checks `custom_generate/requirements.txt` with `check_python_requirements`, and imports the `generate` symbol with `get_class_in_module`. The custom function fully replaces the decoding logic.

**Step 0.b, continuous batching shortcut.** If `kwargs.get("cache_implementation") == "paged"`, `generate` warns and switches to `generate_batch`. It converts `inputs` (or `input_ids`) to a list of lists of ints, rejects `stopping_criteria`, `prefix_allowed_tokens_fn`, `assistant_model`, `streamer`, `negative_prompt_ids` and `negative_prompt_attention_mask` with `NotImplementedError`, warns that `synced_gpus` and `num_beams` are ignored, calls `self.generate_batch(...)`, then rebuilds a tensor from `prompt_ids + generated_tokens` per request and returns it with an extra batch dimension. Continuous batching itself is in §10.

**Step 1, config and mode.** `_extract_generation_mode_kwargs` (`utils.py:2583`) pulls `tokenizer`, `assistant_tokenizer`, `assistant_model`, `streamer` and `synced_gpus` out of the arguments. `synced_gpus` defaults to true only when DeepSpeed ZeRO-3 or FSDP is active and the world size is above one. Next `generate` records `has_default_max_length` and `has_default_min_length`, then calls `_prepare_generation_config` (section 4 below). Then `generation_config.get_generation_mode(assistant_model)` picks a `GenerationMode`. `_get_deprecated_gen_repo` may map an old mode to a Hub repo. `decoding_method` is set to a user callable, or to the bound class method named by the module-level `GENERATION_MODES_MAPPING` dict (`utils.py:144`). Then `_validate_model_kwargs(model_kwargs.copy())` and `_validate_generation_mode(...)` run. If the mode is deprecated, `generate` calls itself again with `custom_generate=<hub repo>`.

**Step 2, defaults for the two lists.** `logits_processor` and `stopping_criteria` become empty `LogitsProcessorList` and `StoppingCriteriaList` when the caller passed `None`.

**Step 3, model inputs.** `_prepare_model_inputs(inputs, generation_config.bos_token_id, model_kwargs)` returns `inputs_tensor`, `model_input_name` and the updated `model_kwargs`. `batch_size` is `inputs_tensor.shape[0]`. If the decoding method accepts an `inputs_tensor` argument, it is added to `generation_mode_kwargs` (assisted decoding needs it to rerun the encoder).

**Step 4, special tokens and other kwargs.** `_prepare_special_tokens(...)` converts the token ids to tensors (section 5). For decoder-only models it warns on right-padding. `use_cache` is forced to true when a decoder-only model is given `inputs_embeds`. The attention mask is created by `_prepare_attention_mask_for_generation` when it is missing, and a 2D check is done when it is present. `position_ids` are created by `_prepare_position_ids_for_generation` when missing. An all-ones attention mask is dropped (set to `None`) to save work, except for Flash Attention with a static cache, and its length is stored as `generation_config._mask_length`. `_maybe_prepare_encoder_kwargs_for_generation` runs the encoder or the multimodal encoder when needed.

**Step 5, `input_ids`.** For encoder-decoder models, `_prepare_decoder_input_ids_for_generation` builds the decoder start. For decoder-only models, `input_ids` is either `inputs_tensor` or `model_kwargs.pop("input_ids")`. Then `_expand_inputs_for_generation` repeats the batch for `max(num_beams, num_return_sequences)`. `heal_tokens` may rewrite the prompt tail when `token_healing` is on. The prompt is sent to the streamer with `streamer.put(input_ids.cpu())`.

**Step 6, lengths.** `input_ids_length` is recorded. `_prepare_generated_length` resolves `max_length` and `min_length` from the `max_new_tokens`/`min_new_tokens` variants (section 6). If the model forward accepts `logits_to_keep`, it is set to 1 to compute only the last-token logits. `_validate_generated_length` raises or warns on impossible lengths.

**Step 7, cache.** `max_cache_length = generation_config.max_length - 1`, corrected for `inputs_embeds`, then `_prepare_cache_for_generation` (section 7). A device mismatch warning follows.

**Step 8, processors and criteria.** `_get_logits_processor(...)` and `_get_stopping_criteria(...)` build the two lists (section 8). `model_kwargs["use_cache"]` is set from the config.

**Step 9, dispatch.** `decoding_method(self, input_ids, logits_processor=..., stopping_criteria=..., generation_config=..., **generation_mode_kwargs, **model_kwargs)` runs the loop, and its result is returned unchanged.

### 2. Choosing the generation mode

The mode logic is `GenerationConfig.get_generation_mode` (`configuration_utils.py:544`). There is no method named `_get_generation_mode` at this commit. The `GenerationMode` enum (`configuration_utils.py:78`) has nine values, listed in the table below.

The decision order is:

1. If `constraints` or `force_words_ids` is set, the mode is `CONSTRAINED_BEAM_SEARCH`.
2. Else if `num_beams` is `None` or 1: if `do_sample` is not true, the mode is `CONTRASTIVE_SEARCH` when `top_k > 1` and `penalty_alpha > 0`, otherwise `GREEDY_SEARCH`. If `do_sample` is true, the mode is `SAMPLE`.
3. Else (`num_beams > 1`): `GROUP_BEAM_SEARCH` if `num_beam_groups > 1`, else `BEAM_SAMPLE` if `do_sample` is true, else `BEAM_SEARCH`.
4. Assisted generation then overrides `greedy_search` or `sample` when `assistant_model`, `use_mtp`, `prompt_lookup_num_tokens` or `assistant_early_exit` is set. Other base modes only get a warning.
5. DoLa overrides `greedy_search` or `sample` when `dola_layers` is set, with the same warning pattern.

`GENERATION_MODES_MAPPING` (`utils.py:144`) maps the enum to a method name or a Hub repo. `SAMPLE` and `GREEDY_SEARCH` both go to `_sample`. `BEAM_SEARCH` and `BEAM_SAMPLE` both go to `_beam_search`. `ASSISTED_GENERATION` goes to `_assisted_decoding`. The deprecated modes (`DOLA_GENERATION`, `CONTRASTIVE_SEARCH`, `GROUP_BEAM_SEARCH`, `CONSTRAINED_BEAM_SEARCH`) map to `transformers-community/...` repos. This is why `_group_beam_search`, `_constrained_beam_search`, `_diverse_group_beam_search` and `_contrastive_search` are not in `utils.py` at this commit: they were moved out to `custom_generate` repos. `_get_deprecated_gen_repo` (`utils.py:2559`) logs a warning and raises if `trust_remote_code` is not set.

`_validate_generation_mode` (`utils.py:1906`) checks the model's optional `_supported_generation_modes` list, forbids a `streamer` with beam search, requires `num_return_sequences == 1` for assisted generation, and checks assistant-model compatibility (encoder shapes, tokenizer presence, `assistant_tokenizer` only when vocabularies differ).

### 3. `GenerationConfig`: fields, construction, merge, validation

`GenerationConfig` (`configuration_utils.py:96`) takes only `**kwargs` in `__init__`. Each field is consumed with `kwargs.pop(name, None)`, so anything left over is stored as a custom attribute (unless the config came from a model config, `_from_model_config`). It then calls `self.validate(user_set_attributes=set(original_kwargs))`.

The fields fall into these groups:

- **Length:** `max_length`, `max_new_tokens`, `min_length`, `min_new_tokens`, `early_stopping` (true, false or `"never"`), `max_time`, `stop_strings`.
- **Strategy:** `do_sample`, `num_beams`, `use_mtp`.
- **Cache:** `use_cache`, `cache_implementation`, `cache_config`, `max_cache_len`.
- **Logits control (processors and warpers):** `temperature`, `top_k`, `top_p`, `min_p`, `top_h`, `typical_p`, `epsilon_cutoff`, `eta_cutoff`, `repetition_penalty`, `encoder_repetition_penalty`, `length_penalty`, `no_repeat_ngram_size`, `bad_words_ids`, `renormalize_logits`, `forced_bos_token_id`, `forced_eos_token_id`, `remove_invalid_values`, `exponential_decay_length_penalty`, `suppress_tokens`, `begin_suppress_tokens`, `sequence_bias`, `token_healing`, `guidance_scale`, `watermarking_config`.
- **Output options:** `num_return_sequences`, `output_attentions`, `output_hidden_states`, `output_scores`, `output_logits`, `output_num_accepted_tokens`, `return_dict_in_generate`. `extra_output_flags` names the four `output_*` flags that need `return_dict_in_generate`.
- **Special tokens:** `pad_token_id`, `bos_token_id`, `eos_token_id`.
- **Encoder-decoder:** `encoder_no_repeat_ngram_size`, `decoder_start_token_id`.
- **Assistant (draft model):** `is_assistant`, `num_assistant_tokens`, `num_assistant_tokens_schedule`, `assistant_confidence_threshold`, `prompt_lookup_num_tokens`, `max_matching_ngram_size`, `assistant_early_exit`, `assistant_lookbehind`, `target_lookbehind`, `assistant_ensemble_weight`, `speculation_type`.
- **Performance:** `compile_config`, `disable_compile`.
- **Deprecated, moved to the Hub or to `ContinuousBatchingConfig`:** `continuous_batching_config`, `low_memory`, `penalty_alpha`, `dola_layers`, `diversity_penalty`, `num_beam_groups`, `constraints`, `force_words_ids`.
- **Other:** `prefill_chunk_size`.
- **Runtime tensor fields:** `_bos_token_tensor`, `_eos_token_tensor`, `_pad_token_tensor`, `_decoder_start_token_tensor`, `_original_object_hash`, `_mask_length`. These are set later, not by the user.

Construction has several paths:

- `from_pretrained` (`configuration_utils.py:962`) resolves one revision, finds `generation_config.json` (`GENERATION_CONFIG_NAME` in `src/transformers/utils/__init__.py:301`) through `cached_file`, loads the JSON and calls `from_dict` (or `from_model_config` when `_from_model_config=True`). It stores `_original_object_hash` to detect later changes.
- `from_dict` (`configuration_utils.py:1139`) calls `cls(**{**config_dict, **kwargs})` and then `config.update(**kwargs)`. The leftover kwargs are returned when `return_unused_kwargs=True`.
- `from_model_config` (`configuration_utils.py:1300`) turns a model config into a generation config. It drops `None` values, builds with `_from_model_config=True`, then copies any still-default generation attribute that also lives in the decoder or text config. If any `output_*` flag is true, it sets `return_dict_in_generate=True`. It also sets the hash.
- `update` (`configuration_utils.py:1349`) is the merge primitive. With `defaults_only=True` it writes only into attributes that are `None`. With `allow_custom_entries=True` it can add new attributes. It validates afterwards and returns the unused keys.

Validation is `GenerationConfig.validate(strict=False, user_set_attributes=None)` (`configuration_utils.py:657`). It checks single values (`early_stopping`, positive `max_new_tokens`, `assistant_ensemble_weight` in `(0, 1)`, a valid `cache_implementation`, `max_cache_len` only with static caches, `compile_config` type) and combinations (sampling-only flags without `do_sample`, beam-only flags with one beam, `num_return_sequences` limits, cache flags with `use_cache=False`, `output_*` without `return_dict_in_generate`, forced tokens that are suppressed, `generate`-only arguments stored in the config). Minor issues become one warning, or an error when `strict=True`. `_should_warn` (`configuration_utils.py:61`) keeps warnings for values the user set, not values inherited from a model file.

The defaults are not in `__init__`. `_get_default_generation_params` (`configuration_utils.py:611`) returns `max_length: 20`, `do_sample: False`, `use_cache: True`, `num_beams: 1`, `temperature: 1.0`, `top_k: 50`, `top_p: 1.0`, `repetition_penalty: 1.0`, `length_penalty: 1.0`, `num_return_sequences: 1`, `num_assistant_tokens: 20` and more. `_prepare_generation_config` applies them when they are unset.

`to_diff_dict` serializes only fields that differ from a fresh `GenerationConfig()`. That is why a saved `generation_config.json` is small.

### 4. `_prepare_generation_config`: priority and conflicts

`_prepare_generation_config` (`utils.py:2092`) defines the priority: **call kwargs or the passed `generation_config` > `self.generation_config` (the model's file) > global defaults**.

1. If no `generation_config` was passed, it first checks `self.config._get_generation_parameters()`. If the model config still holds generation parameters, it raises `ValueError`: controlling generation through `model.config` is no longer supported, and the message tells the user to use `model.generation_config`. Otherwise it creates a bare `GenerationConfig()`.
2. It deep-copies the config (`copy.deepcopy`), so the model's object is never changed.
3. It saves `user_max_length` and `user_min_length` before defaults hide who set them.
4. It applies `self.generation_config.to_dict()` with `defaults_only=True, allow_custom_entries=True`, then `_get_default_generation_params()` with `defaults_only=True`.
5. It applies `**kwargs` last with `generation_config.update(**kwargs)`. The returned unused keys become `model_kwargs` and are later checked by `_validate_model_kwargs`.

Warnings and errors in this path:

- `max_new_tokens` set together with `max_length` logs a warning that `max_new_tokens` wins.
- If neither the user nor the model set `max_length`, it warns that the model-agnostic default (20) is used and recommends `max_new_tokens`.
- `min_new_tokens` together with `min_length` logs the same kind of warning.
- `cache_implementation == "hybrid"` is reset to `None`, because the sliding-window default is now the dynamic cache.
- Passing a `generation_config` object plus extra generation kwargs logs a deprecation warning (`logger.warning_once`).
- `output_attentions` and `output_hidden_states` are copied into `model_kwargs`, so the forward pass returns the tensors the loop wants to record.

The returned tuple is `(generation_config, model_kwargs)`.

### 5. Input preparation

**`_prepare_model_inputs` (`utils.py:827`).** It picks `input_name`: the encoder's `main_input_name` for encoder-decoder models whose encoder differs, else the model's `main_input_name`. It pops `model_kwargs[input_name]`, and rejects passing both `inputs` and the same kwarg. If `input_ids` and `inputs_embeds` are both present, it either drops a `None` embed, or (decoder-only) checks that `prepare_inputs_for_generation` accepts `inputs_embeds`, keeps `input_ids` for bookkeeping and switches the main input, or (encoder-decoder) rejects both at once. Finally `_maybe_initialize_input_ids_for_generation` fills a missing input.

**`_maybe_initialize_input_ids_for_generation` (`utils.py:892`).** If inputs exist, return them. For encoder-decoder models with `encoder_outputs`, it returns dummy `-100` ids with the encoder's shape, as a sanity check. Otherwise it infers the batch size from the first tensor in `model_kwargs`, returns an empty `(batch, 0)` tensor for `inputs_embeds`, or requires `bos_token_id` and returns `bos` ids of shape `(batch, 1)`.

**`_prepare_attention_mask_for_generation` (`utils.py:956`).** It builds an all-ones mask by default. It can infer a real mask only when the input is 2D integer ids, the pad token appears, and the pad token is not also an eos token. In that case it uses `inputs_tensor.ne(pad_token_id)`.

**`_prepare_position_ids_for_generation` (`utils.py:932`).** With an attention mask it uses `mask.cumsum(-1) - 1`, with padded positions set to 0. Without a mask it uses `arange(seq_length + past_length)`, where `past_length` comes from `cache.get_seq_length()`.

**Encoder kwargs.** `_maybe_prepare_encoder_kwargs_for_generation` (`utils.py:990`) sends encoder-decoder models to `_prepare_text_encoder_decoder_kwargs_for_generation` (`utils.py:1018`) and multimodal models to `_prepare_multimodal_encoder_kwargs_for_generation` (`utils.py:1059`). The text path fixes the Accelerate device hook when the model is sharded, filters the kwargs the encoder accepts, adds the output flags, and runs `encoder(**encoder_kwargs)` into `model_kwargs["encoder_outputs"]`. The multimodal path calls `get_image_features` or `get_video_features` and stores `mm_encoder_outputs`.

**`_prepare_decoder_input_ids_for_generation` (`utils.py:1093`).** It takes user `decoder_input_ids` (or `input_ids` when that is not the model's main input), reshapes or repeats `decoder_start_token_id` to `(batch, 1)`, prepends it when the user sequence does not start with it (and grows `decoder_attention_mask` too), and skips that for Donut and Whisper.

**`_expand_inputs_for_generation` (`utils.py:1223`).** With `expand_size = max(num_beams, num_return_sequences)`, it repeats every tensor on the batch dimension with `repeat_interleave`. It expands multimodal encoder outputs first with `_expand_multimodal_outputs`, so image placeholders stay aligned. Encoder outputs are shallow-copied and expanded too.

**`_prepare_special_tokens` (`utils.py:2399`).** It turns `bos`, `eos`, `pad` and `decoder_start` into tensors on the right device. For encoder-decoder models, `decoder_start` falls back to `bos`. It makes `eos` one-dimensional. If `pad` is missing it uses the first `eos`, and warns when the batch is larger than one and no attention mask was given. It also warns when eos is also pad, or is not a positive integer. It writes the tensor forms back as `_bos_token_tensor`, `_eos_token_tensor`, `_pad_token_tensor` and `_decoder_start_token_tensor`. The underscore names keep `torch.compile` from seeing a shape change.

### 6. Length: `max_new_tokens` against `max_length`

`max_length` counts the whole sequence, prompt included. `max_new_tokens` counts only the new tokens. `_prepare_generated_length` (`utils.py:2050`) makes them consistent:

- If `max_new_tokens` is set: `max_length = max_new_tokens + input_ids_length`. It wins.
- Else if the input is `inputs_embeds` and its length differs from `input_ids_length`, for decoder-only models with no user length: subtract the embed length from `max_length`.
- Else if `has_default_max_length` (nobody set `max_length`): `max_length = max_length + input_ids_length`, capped by `config.max_position_embeddings` when the model has one. This is how the default 20 becomes "20 new tokens".
- The same three cases are repeated for `min_new_tokens`/`min_length`.

`_validate_generated_length` (`utils.py:2012`) raises when `input_ids_length >= max_length`, and warns when `min_length > max_length` or `min_new_tokens + input_ids_length > max_length`.

Per-model defaults come from `generation_config.json`. During `from_pretrained`, `GenerationMixin.adjust_generation_fn` (`utils.py:557`) loads it with `GenerationConfig.from_pretrained(...)`, falling back to `config.json` with `_from_model_config=True`. Separately, when a model object is built, `modeling_utils.py` sets `self.generation_config` from the model config (`src/transformers/modeling_utils.py:1274`). So a model always has a `generation_config`, and a Hub file can override it.

### 7. Cache preparation

`_prepare_cache_for_generation` (`utils.py:2282`) decides what `model_kwargs["cache"]` will be. It has three early exits:

1. The user already passed `cache`. Then `cache_implementation` must be unset (else `ValueError`), a tuple cache raises `ValueError`, and the object is marked `_is_user_defined = True`.
2. `generation_config.use_cache is False`: return with no cache.
3. The model does not support a default `DynamicCache` (`_supports_default_dynamic_cache`, which excludes names like `reformer`, `xlnet`, `rwkv`, `xlstm` and old `minimax`): warn if `cache_implementation` was set, and return.

Otherwise it builds one:

- **Static implementations** (`ALL_STATIC_CACHE_IMPLEMENTATIONS`: `static`, `offloaded_static` plus deprecated names): `max_cache_length` is raised to `generation_config.max_cache_len` when that is set, and the batch is `max(num_beams, num_return_sequences) * batch_size`. `_prepare_static_cache` (`utils.py:2211`) creates a `StaticCache(config=text_config, max_cache_len=effective_length, offloading=...)`, using the maximum of the current length and `self._previous_max_cache_length` to avoid recompilation. Encoder-decoder models get a second `StaticCache` for cross-attention, wrapped in `EncoderDecoderCache`. With chunked prefill, `early_initialization` is called when the shape can be computed by `_get_static_cache_init_shape`.
- **`"quantized"`:** rejects encoder-decoder or unsupported models, deep-copies `cache_config`, defaults its `config`, reads `backend` (default `"quanto"`), and builds `QuantizedCache(backend=backend, **cache_config)`.
- **Everything else** (`None`, `"dynamic"`, `"offloaded"`): builds `DynamicCache(config=text_config)`, with `offloading=True` for `"offloaded"`.

Encoder-decoder models that still have a plain self-attention cache get it wrapped in `EncoderDecoderCache(self_cache, DynamicCache(...))`. If the config marks this run as an assistant, `activate_past_recording(recurrent_states_to_keep=num_assistant_tokens)` lets the cache roll back after draft verification.

The cache classes themselves are section 11. This function only chooses and sizes them. One detail: it accepts `generation_mode` as an argument, but the body at this commit does not read it.

### 8. Logits processors and stopping criteria

`_get_logits_processor` (`utils.py:1442`) builds a `LogitsProcessorList` in a deliberate order:

1. Classifier-free guidance (`UnbatchedClassifierFreeGuidanceLogitsProcessor`) when `guidance_scale` is not `None` and not 1.
2. `SequenceBiasLogitsProcessor` when `sequence_bias` is set.
3. Encoder and decoder repetition penalties, then no-repeat n-gram processors (encoder and decoder).
4. `NoBadWordsLogitsProcessor`, `MinLengthLogitsProcessor`, `MinNewTokensLengthLogitsProcessor`.
5. `PrefixConstrainedLogitsProcessor` when `prefix_allowed_tokens_fn` is given.
6. Forced BOS and forced EOS processors.
7. `InfNanRemoveLogitsProcessor`, exponential decay length penalty, suppress tokens and begin-suppress tokens.

Then the sampling-only warpers are added only when `generation_config.do_sample` is true: temperature, top-h, top-k, top-p, min-p, typical-p, epsilon and eta. Beam search keeps at least `len(eos) + 1` tokens alive (`min_tokens_to_keep`). Watermarking is added after all of them, then `LogitNormalization` when `renormalize_logits` is true. Finally `_merge_criteria_processor_list` merges the user list. A user processor replaces a generated one of the same type. Other user processors are inserted at `custom_insert_idx` (just before warpers and normalization) when there are user processors, else appended.

`_get_stopping_criteria` (`utils.py:1697`) adds `MaxLengthCriteria` (with `max_position_embeddings`), `MaxTimeCriteria`, `StopStringCriteria` (requires a tokenizer), `EosTokenCriteria`, and `ConfidenceCriteria` for an assistant with a positive confidence threshold. It then merges the user list.

`_merge_criteria_processor_list` (`utils.py:1735`) is shared by both. For each default entry it looks for a user entry of the same type. If found, it warns when the two are not equal (using `best_effort_equal`) and keeps the user one.

### 9. Inside `_sample`: the decoding loop

`_sample` (`utils.py:3153`) serves greedy search and sampling. Greedy is sampling with a different token pick.

Setup: read `pad_token_id`, the output flags and `do_sample` from the config. `has_eos_stopping_criteria` is true when any criterion has an `eos_token_id` attribute. Create tuples for scores, raw logits, attentions, cross-attentions and hidden states only when `return_dict_in_generate` and the matching flag are true. Create `unfinished_sequences = ones(batch)`, `this_peer_finished = False`, and align `pad_token_id` with the `input_ids` device.

Prefill: `outputs = self._prefill(input_ids, generation_config, model_kwargs, is_first_iteration=not generation_config.is_assistant)` (`utils.py:4328`). `_prefill` slices inputs when restarting from an existing cache, and either runs one forward or splits the prompt into `prefill_chunk_size` chunks, forwarding each chunk and updating the cache. Chunked prefill also slices multimodal encoder outputs by placeholder position.

Stop bookkeeping: `cache` comes from the prefill output. `cache_is_returned` is true when the user asked for a dict output or passed the cache. `will_compile` is `_valid_auto_compile_criteria(...)`. If `DeferredStopCheck.is_supported(...)`, the loop uses `DeferredStopCheck`, else `StopCheck`. `model_forward` is `_get_model_forward(will_compile, cache, compile_config)`, which returns either `self.__call__` or a compiled wrapper.

The per-step path of the loop:

```mermaid
flowchart LR
    P["_prefill()"] --> F{"prefill consumed?"}
    F -- "no" --> U["reuse prefill output"]
    F -- "yes" --> PF["prepare_inputs_for_generation() then forward"]
    U --> LP["logits_processor()"]
    PF --> LP
    LP --> TK{"do_sample?"}
    TK -- "yes" --> MS["softmax then multinomial"]
    TK -- "no" --> AR["argmax"]
    MS --> AP["append token and update mask"]
    AR --> AP
    AP --> SC["stopping_criteria() and stop_check()"]
    SC -- "unfinished" --> F
    SC -- "finished" --> FIN["finish() then undo steps and build output"]
```

The loop `while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device)` does this per step:

1. If the prefill was already consumed, prepare inputs with `prepare_inputs_for_generation(input_ids, next_sequence_length=1 if use_cache else None, **model_kwargs)` and run `model_forward(**model_inputs, return_dict=True)`.
2. `_update_model_kwargs_for_generation` writes `outputs["cache"]` into `model_kwargs`, extends `token_type_ids`, `mm_token_type_ids`, `position_ids` and the attention mask by one.
3. With `synced_gpus` and a finished peer, skip the rest of the step.
4. Take `next_token_logits = outputs.logits[:, -1]` as float32 on the `input_ids` device, with `copy=True` so the big logits are not kept alive.
5. `next_token_scores = logits_processor(input_ids, next_token_logits)`. `LogitsProcessorList.__call__` runs every processor in order (`logits_process.py:70`).
6. Record `scores` (processed), `logits` (raw), attentions and hidden states when asked.
7. Pick the token. If `do_sample`: `probs = softmax(next_token_scores)` and `next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)`. Else `next_tokens = torch.argmax(next_token_scores, dim=-1)`.
8. If there is an eos criterion, finished rows get `pad_token_id` instead: `next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)`.
9. Append: `input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)`.
10. `unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)`.
11. `this_peer_finished = stop_check(unfinished_sequences, next_tokens, input_ids.shape[1])`. `StopCheck.__call__` streams the token and returns `unfinished_sequences.max() == 0`. `DeferredStopCheck` copies that flag and the token asynchronously into pinned buffers, reads the previous step's copy after an event sync, and so reports the stop one step late. This avoids a host stall on CUDA and MPS. `finish()` synchronizes the buffers, crops the cache if it was returned, and returns how many steps to undo.
12. `del outputs` frees the logits.

After the loop, `steps_to_undo = stop_check.finish()`. `_undo_generation_steps` (`utils.py:376`) drops the extra token and the extra recorded tuples. `streamer.end()` is called. Finally the method builds `GenerateEncoderDecoderOutput` or `GenerateDecoderOnlyOutput` if `return_dict_in_generate`, else returns `input_ids`.

`_has_unfinished_sequences` (`utils.py:3055`) is the distributed stop. With `synced_gpus` it all-reduces a flag (0 for finished, 1 for running) across ranks and continues while any rank runs. Otherwise it simply returns `not this_peer_finished`.

### 10. Beam search

`_beam_search` (`utils.py:3610`) covers beam search and beam sampling.

Setup: read the config flags. `batch_size = input_ids.shape[0] // num_beams` and `decoder_prompt_len = cur_len`. `beams_to_keep = max(2, 1 + number_of_eos_tokens) * num_beams`. The extra candidates keep at least `num_beams` live beams when many continuations hit eos. `top_num_beam_mask` marks the first `num_beams` of them. `low_memory=True` raises `ValueError` (dropped in the refactor).

State tensors:

- `running_sequences` `(batch, num_beams, max_length)`, prefilled with the prompt, and `running_beam_indices` `(batch, num_beams, max_length - cur_len)`, filled with `-1`.
- `running_beam_scores`: zeros for beam 0 and `-1e9` for the others, so the first step only explores the first beam. `beam_scores` holds the finished-beam scores, all `-1e9` at the start.
- Flags: `is_sent_finished`, `is_early_stop_heuristic_unsatisfied` and `next_token_hits_stopping_criteria`.

Prefill runs through `_prefill` like in `_sample`.

Each loop step:

1. Forward the flattened running beams through `prepare_inputs_for_generation` and the model.
2. Update the cache in `model_kwargs` with `_update_model_kwargs_for_generation`.
3. `log_probs = log_softmax(logits)`, then the logits processors run on them. Beam search applies processors to log-probabilities, not raw logits.
4. Unflatten to `(batch, beams, vocab)`, add `running_beam_scores`, reshape to `(batch, beams * vocab)`.
5. `_get_top_k_continuations` (`utils.py:3476`) picks `beams_to_keep` candidates with `torch.topk`, or with `torch.multinomial` over the softmax when `do_sample` (beam sampling). It recovers the source beam by `index // vocab_size` and the token by `index % vocab_size`, gathers sequences and beam indices, writes the new token, and stores the real beam index (plus batch offset).
6. `stopping_criteria` runs on the flattened top-k sequences and is unflattened back.
7. `_get_running_beams_for_next_iteration` (`utils.py:3533`) sets the score of stopped candidates to `-1e9`, then keeps the best `num_beams` for the next step.
8. `_update_finished_beams` (`utils.py:3555`) applies the length penalty (`score / (cur_len + 1 - prompt_len) ** length_penalty`), masks full batches and hopeless batches, and merges the new finished sequences with the old ones. It keeps the best `num_beams` overall.
9. Cache reorder: `beam_idx = _flatten_beam_dim(running_beam_indices[..., cur_len - decoder_prompt_len])`. Then `self._reorder_cache(cache, beam_idx)` if the model has that method, else `cache.reorder_cache(beam_idx)`, else `ValueError`.
10. `cur_len += 1`, `_check_early_stop_heuristic` updates the heuristic flag, and `_beam_search_has_unfinished_sequences` sets `this_peer_finished`.

The early-stop heuristic (`utils.py:3407`) compares the best possible running score (with a hypothetical length) against the worst finished score. `early_stopping="never"` with a positive length penalty uses `max_length`; otherwise it uses the current length. The canonical algorithm needs `early_stopping="never"` and `length_penalty=0.0`, which are not the defaults.

At the end, the method takes the first `num_return_sequences` beams, flattens them, and crops the static tensors using the `beam_indices` (which hold `-1` after the last real step). Then it returns a beam output object or the tensor.

Group beam search, constrained beam search and diverse group beam search are not in this file at this commit. `GENERATION_MODES_MAPPING` sends them to Hub repos, as described in section 2.

### 11. Assisted decoding

`_assisted_decoding` (`utils.py:3954`) is a speculative loop: a small draft model or a lookup proposes several tokens, and the target model checks them in one forward pass.

Setup: `cache` must be present (`RuntimeError` otherwise), and `cache.activate_past_recording()` is called because rejected draft tokens must be rolled back. The candidate generator is built by `_get_candidate_generator` (`utils.py:1319`), which picks a class from `candidate_generator.py` based on the config: for example `AssistedCandidateGenerator`, `PromptLookupCandidateGenerator`, `MTPCandidateGenerator`, or `UniversalSpeculativeDecodingGenerator` when tokenizers differ. Candidate generators are section 10. Assisted decoding requires `batch_size == 1`.

Each loop iteration:

1. Ask the generator for `candidate_input_ids` (and optional `candidate_logits`), passing `model_outputs`, `is_first_iteration` and `n_last_matches` when it needs them. The candidate length is the number of new draft tokens.
2. Copy `model_kwargs` and extend the attention mask, token type ids and position ids to the candidate length. Prepare model inputs for `candidate_length + 1` tokens (except on the first iteration). Set `logits_to_keep = candidate_length + 1`. Call `cache.activate_past_recording(recurrent_states_to_keep=candidate_length + 1)`.
3. Run one target forward over prompt plus candidates. The first iteration is not compiled.
4. After prefill, check `outputs.cache.is_croppable` and raise if not: some caches cannot roll back.
5. `new_logits = outputs.logits[:, -candidate_length - 1:]`. Apply the logits processors position by position.
6. Accept tokens. If `do_sample` and candidate logits exist, `_speculative_sampling` (`utils.py:4487`) applies the speculative sampling rule: accept draft token `x` with probability `p(x)/q(x)` (clipped to 1), else sample from the residual `max(p - q, 0)` normalized. With `assistant_ensemble_weight` it uses the mixture `v = w*p + (1-w)*q`. Otherwise it compares the target's selected tokens with the candidate tokens. `n_matches` is the matching prefix length, and `valid_tokens` is that prefix plus the target bonus token.
7. If an eos token appears among the accepted tokens, cut the sequence right after the first eos.
8. Append `valid_tokens` to `input_ids` and stream them.
9. `outputs.cache.crop(-(candidate_length - n_matches))` removes the rejected states.
10. `candidate_generator.update_candidate_strategy(input_ids, new_logits, n_matches)` adapts the draft length.
11. `_update_model_kwargs_for_generation(..., num_new_tokens=n_matches + 1)` grows the mask and position ids.
12. Record scores, logits, attentions and hidden states. Then update `unfinished_sequences` from `stopping_criteria`, set `this_peer_finished`, and clear `is_first_iteration`.

The output is a normal non-beam output, plus a list of accepted-token counts when `output_num_accepted_tokens` is true.

### 12. Outputs

`return_dict_in_generate=True` makes the loop return a `ModelOutput`. There are four classes (`utils.py:186` to `utils.py:314`):

- `GenerateDecoderOnlyOutput`: `sequences`, `scores`, `logits`, `attentions`, `hidden_states`, `cache`.
- `GenerateEncoderDecoderOutput`: the same plus `encoder_attentions`, `encoder_hidden_states`, `cross_attentions` and `decoder_*` variants.
- `GenerateBeamDecoderOnlyOutput`: `sequences`, `sequences_scores`, `scores`, `logits`, `beam_indices`, `attentions`, `hidden_states`, `cache`.
- `GenerateBeamEncoderDecoderOutput`: the beam fields plus the encoder/decoder cross fields.


`output_scores` stores the **processed** scores (after logits processors). `output_logits` stores the **raw** logits. `output_attentions` and `output_hidden_states` store per-step tuples. All of them are ignored unless `return_dict_in_generate` is true, which `GenerationConfig.validate` warns about. The cache is put in the output only when a cache lives in `model_kwargs` at the end.

### 13. Compilation in the loop

`_valid_auto_compile_criteria` (`utils.py:2481`) decides whether to compile the forward: it needs a compilable device and cache, no `disable_compile`, and no CPU or disk offload. `_get_model_forward` (`utils.py:2532`) then returns `self.__call__` or a compiled wrapper, after adjusting the config for Flash Attention and cache limits.

### 14. Where continuous batching hooks in

`GenerationMixin` inherits `ContinuousMixin` (`utils.py:525`), so `generate_batch` is always available. The only automatic switch from `generate` is the `cache_implementation == "paged"` branch in step 0.b. The real entry points are `init_continuous_batching`, `continuous_batching_context_manager` and `generate_batch` in `continuous_batching/continuous_api.py` (`ContinuousMixin` at line 1449, `generate_batch` at line 1569). `ContinuousBatchingConfig` lives in `configuration_utils.py:1705` and holds paging and scheduling options such as `page_size`, `num_blocks`, `max_batch_tokens`, `scheduler_type`, `use_cuda_graph` and `max_memory_percent`. The scheduler, paged attention and batching internals are in §10.

## Key data structures

| class | fields (main) | meaning |
| --- | --- | --- |
| `GenerationMode` (`configuration_utils.py:78`) | enum values `greedy_search`, `sample`, `beam_search`, `beam_sample`, `assisted_generation`, `contrastive_search`, `dola_generation`, `constrained_beam_search`, `group_beam_search` | Names the decoding strategy that `generate` will dispatch to. |
| `GenerationConfig` (`configuration_utils.py:96`) | `max_length`, `max_new_tokens`, `do_sample`, `num_beams`, `use_cache`, `cache_implementation`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `length_penalty`, `pad/bos/eos_token_id`, `return_dict_in_generate`, `output_*`, `is_assistant`, `num_assistant_tokens`, `compile_config` | One object with every generation option, merged from file and kwargs. |
| `GenerationConfig` runtime fields | `_eos_token_tensor`, `_pad_token_tensor`, `_bos_token_tensor`, `_decoder_start_token_tensor`, `_mask_length`, `_original_object_hash` | Tensor forms of special tokens and bookkeeping. Set by `_prepare_special_tokens` and loaders. |
| `ContinuousBatchingConfig` (`configuration_utils.py:1705`) | `page_size`, `num_blocks`, `num_sectors`, `max_batch_tokens`, `max_memory_percent`, `scheduler_type`, `use_cuda_graph`, `max_queue_size`, `cpu_offload_space` | Options for continuous batching (internals in §10). |
| `StopCheck` (`utils.py:387`) | `streamer` | Per-step stop decision plus streamer call. |
| `DeferredStopCheck` (`utils.py:405`) | `max_length`, `cache`, `slots`, `counter`, `stop_reported` | One-step-late stop check with pinned buffers and cache rollback. |
| `GenerateDecoderOnlyOutput` (`utils.py:186`) | `sequences`, `scores`, `logits`, `attentions`, `hidden_states`, `cache` | Non-beam output for decoder-only models. |
| `GenerateEncoderDecoderOutput` (`utils.py:222`) | the above plus encoder/decoder/cross fields | Non-beam output for encoder-decoder models. |
| `GenerateBeamDecoderOnlyOutput` (`utils.py:270`) | `sequences`, `sequences_scores`, `scores`, `logits`, `beam_indices`, `attentions`, `hidden_states`, `cache` | Beam output for decoder-only models. |
| `GenerateBeamEncoderDecoderOutput` (`utils.py:314`) | the beam fields plus encoder/decoder/cross fields | Beam output for encoder-decoder models. |

## Pseudocode

Simplified `generate` skeleton (not the real code):

```python
# simplified: the real generate is decorated and has many validation branches
def generate(self, inputs=None, generation_config=None, **kwargs):
    if isinstance(custom_generate := kwargs.pop("custom_generate", None), str):
        fn = self.load_custom_generate(custom_generate, trust_remote_code=kwargs.pop("trust_remote_code", None))
        return fn(model=self, inputs=inputs, **kwargs)

    if kwargs.get("cache_implementation") == "paged":
        return self.generate_batch(inputs.tolist(), **kwargs)  # continuous batching

    generation_config, model_kwargs = self._prepare_generation_config(generation_config, **kwargs)
    mode = generation_config.get_generation_mode(assistant_model=kwargs.get("assistant_model"))
    decoding_method = getattr(type(self), GENERATION_MODES_MAPPING[mode])
    self._validate_model_kwargs(model_kwargs.copy())
    self._validate_generation_mode(mode, generation_config, kwargs)

    inputs_tensor, name, model_kwargs = self._prepare_model_inputs(inputs, generation_config.bos_token_id, model_kwargs)
    self._prepare_special_tokens(generation_config, device=inputs_tensor.device, batch_size=inputs_tensor.shape[0])
    if model_kwargs.get("attention_mask") is None:
        model_kwargs["attention_mask"] = self._prepare_attention_mask_for_generation(
            inputs_tensor, generation_config, model_kwargs)

    input_ids = inputs_tensor if not self.config.is_encoder_decoder else self._prepare_decoder_input_ids_for_generation(...)
    input_ids, model_kwargs = self._expand_inputs_for_generation(input_ids, expand_size=max(
        generation_config.num_beams, generation_config.num_return_sequences), **model_kwargs)

    generation_config = self._prepare_generated_length(generation_config, input_ids_length=input_ids.shape[1], ...)
    self._validate_generated_length(generation_config, input_ids.shape[1], ...)
    self._prepare_cache_for_generation(generation_config, model_kwargs, ...)

    logits_processor = self._get_logits_processor(generation_config=generation_config, ...)
    stopping_criteria = self._get_stopping_criteria(generation_config=generation_config, ...)
    return decoding_method(self, input_ids, logits_processor=logits_processor,
                           stopping_criteria=stopping_criteria, generation_config=generation_config, **model_kwargs)
```

Simplified `_sample` loop (not the real code):

```python
# simplified: output recording, deferred stopping and device handling are omitted
inputs_tensor, model_input_name, model_kwargs = self._prepare_model_inputs(...)
unfinished = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
this_peer_finished = False
outputs = self._prefill(input_ids, generation_config, model_kwargs)
prefill_consumed = True

while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
    if prefill_consumed:
        model_inputs = self.prepare_inputs_for_generation(input_ids, next_sequence_length=1, **model_kwargs)
        outputs = self(**model_inputs, return_dict=True)
    model_kwargs = self._update_model_kwargs_for_generation(outputs, model_kwargs)  # cache, mask, positions

    next_token_logits = outputs.logits[:, -1].float()
    next_token_scores = logits_processor(input_ids, next_token_logits)  # all processors and warpers
    if generation_config.do_sample:
        next_tokens = torch.multinomial(torch.softmax(next_token_scores, dim=-1), num_samples=1).squeeze(1)
    else:
        next_tokens = torch.argmax(next_token_scores, dim=-1)

    next_tokens = next_tokens * unfinished + pad_token_id * (1 - unfinished)
    input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
    unfinished = unfinished & ~stopping_criteria(input_ids, scores)
    this_peer_finished = unfinished.max() == 0
    del outputs
```

## Knobs

| knob | where read | effect |
| --- | --- | --- |
| `max_new_tokens` | `_prepare_generated_length`, `utils.py:2061` | Sets `max_length = max_new_tokens + prompt length`. Highest priority. |
| `max_length` | `_prepare_generated_length` | Total length cap. Default 20 from `_get_default_generation_params`. |
| `do_sample` | `get_generation_mode`, `_get_logits_processor`, `_sample`, `_beam_search` | Turns on warpers and multinomial selection. |
| `num_beams`, `num_return_sequences`, `num_beam_groups` | `get_generation_mode`, `_expand_inputs_for_generation`, `_beam_search` | Beam count, output count and group mode. |
| `temperature`, `top_k`, `top_p`, `min_p`, `top_h`, `typical_p`, `epsilon_cutoff`, `eta_cutoff` | `_get_logits_processor` (sampling branch) | Warpers applied when sampling. |
| `repetition_penalty`, `no_repeat_ngram_size`, `bad_words_ids`, `suppress_tokens`, `begin_suppress_tokens`, `sequence_bias`, `prefix_allowed_tokens_fn` | `_get_logits_processor` | Hard or soft changes to the scores before selection. |
| `renormalize_logits` | `_get_logits_processor` | Adds `LogitNormalization` last. |
| `use_cache` | `_prepare_cache_for_generation`, `_sample`, `_beam_search` | Whether a cache is built and whether only one new token is forwarded per step. |
| `cache_implementation` | `_prepare_cache_for_generation`, `generate` step 0.b | Chooses dynamic, static, offloaded, quantized or paged (continuous batching). |
| `cache_config`, `max_cache_len` | `_prepare_cache_for_generation` | Extra cache kwargs and static-cache pre-sizing. |
| `prefill_chunk_size` | `_prefill`, `_prepare_static_cache` | Splits a long prompt into chunks; eagerly initializes the static cache. |
| `compile_config`, `disable_compile` | `_valid_auto_compile_criteria`, `_get_model_forward` | Control automatic `torch.compile` of the forward. |
| `return_dict_in_generate`, `output_scores`, `output_logits`, `output_attentions`, `output_hidden_states` | `_sample`, `_beam_search`, `_assisted_decoding` | What the output object records. |
| `assistant_model`, `prompt_lookup_num_tokens`, `use_mtp`, `assistant_early_exit`, `speculation_type`, `num_assistant_tokens`, `assistant_confidence_threshold`, `assistant_ensemble_weight` | `get_generation_mode`, `_get_candidate_generator`, `_assisted_decoding` | Choose and tune assisted decoding. |
| `stop_strings` | `_get_stopping_criteria` | Adds `StopStringCriteria`; needs a tokenizer. |
| `token_healing` | `generate` step 5, `heal_tokens` | Re-tokenizes the prompt tail and regenerates it with `sequence_bias`. |
| `pad_token_id`, `eos_token_id`, `bos_token_id`, `decoder_start_token_id` | `_prepare_special_tokens` | Tensor forms used by loops and criteria. |
| `TOKENIZERS_PARALLELISM` (environment) | `_valid_auto_compile_criteria`, `utils.py:2528` | Set to `0` when the forward is compiled. |
| `generation_config.json` | `GenerationMixin.adjust_generation_fn`, `utils.py:588` | Per-model defaults loaded at `from_pretrained` time. |

## How it connects

- **From the model architecture (§ model sections):** `generate` needs a forward pass that returns logits, a `prepare_inputs_for_generation` method (defined here at `utils.py:692`), and usually a cache. `GenerationMixin` is mixed into the model class, and `_validate_model_kwargs` inspects `self.forward` and `prepare_inputs_for_generation` signatures.
- **From tokenizers:** `stop_strings` and `token_healing` need a tokenizer, and assisted decoding with different tokenizers needs both tokenizers and a vocabulary translator.
- **To and from the KV cache subsystem (§11):** `_prepare_cache_for_generation` creates and sizes the cache, each loop forwards with it, and beam search reorders it. Cache classes are section 11.
- **To and from speculative decoding and continuous batching (§10):** `_get_candidate_generator` builds candidate generators, and `generate_batch` is the continuous batching entry point. Their internals are section 10.
- **With logits processors and stopping criteria:** `logits_process.py` and `stopping_criteria.py` supply the objects that `_get_logits_processor` and `_get_stopping_criteria` order and merge. The loops call them every step.
- **With pipelines and `from_pretrained`:** `adjust_generation_fn` loads `generation_config.json` during model loading, and pipelines call `generate` with their own config and kwargs.

## Not confirmed

- I did not run any generation. Every behavior above is read from the source at commit 810061e, not from an execution.
- `_prepare_cache_for_generation` accepts `generation_mode` but its body does not read it at this commit. I could not find a use.
- `_reorder_cache` is only defined by some models (for example `XLNet` and `RAG`). For other models beam search relies on `Cache.reorder_cache`. I did not check every cache class.
- `DeferredStopCheck.is_supported` depends on `Cache.is_croppable` and on compile settings. I did not check every cache implementation against it.
- The guide section numbers for neighbouring chapters (§10, §11) are assumed from this one and may differ in the final guide.
- The `custom_generate` Hub repos named in `GENERATION_MODES_MAPPING` are external to this clone. I did not inspect their code.
