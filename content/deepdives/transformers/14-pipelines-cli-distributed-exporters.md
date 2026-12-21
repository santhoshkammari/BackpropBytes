# 14. Pipelines, CLI, distributed, exporters and the remaining edges

> Scope: `src/transformers/pipelines/`, `src/transformers/cli/`, `src/transformers/distributed/`, `src/transformers/exporters/`, `src/transformers/decision/`, `src/transformers/data/`, `src/transformers/modelcard.py`, `src/transformers/debug_utils.py`, `src/transformers/model_debugging_utils.py`, `src/transformers/time_series_utils.py`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    USER["User code or transformers CLI"] --> FAC["pipeline factory"]
    FAC --> REG["SUPPORTED_TASKS registry"]
    FAC --> AUTO["Auto classes"]
    FAC --> BASE["Pipeline base"]
    BASE --> TASK["Task pipeline class"]
    TASK --> PRE["preprocess"]
    TASK --> FWD["_forward"]
    TASK --> POST["postprocess"]
    BASE --> ITER["pt_utils iterators and DataLoader"]
    CLI["transformers command"] --> CHAT["chat client"]
    CLI --> SERVE["serve: FastAPI and ModelManager"]
    SERVE --> TASK
    MODEL["PreTrainedModel"] --> DIST["distributed: TP, PP, EP, FSDP2"]
    MODEL --> EXP["exporters: ONNX, Dynamo, ExecuTorch, OpenVINO"]
    EXP --> RUN["runners"]
    DEC["decision: DecisionConfig and decide"] --> TASK
    DATA["data collators"] --> TRAIN["Trainer"]
    BASE --> CARD["modelcard and debug helpers"]
```

This section covers the outer tools of the library, not the model math.

- A **pipeline** wraps a model, a tokenizer or processor, and a task name into one callable.
- The **factory** `pipeline()` maps a task name to a pipeline class and a default model.
- The **CLI** exposes chat, serve, download, env, version and model scaffolding.
- **Distributed** turns a normal model into a tensor, pipeline, expert or FSDP-sharded model.
- **Exporters** trace a model into ONNX, Dynamo, ExecuTorch or OpenVINO and run it again.
- **Decision** answers typed questions in one forward pass instead of generating text.

## What this part does

The model core (§02, §05, §06) runs a forward pass. This part adds the user-facing layers.

**Pipelines** turn a raw Python value into model inputs, run the model, and turn the output back into a friendly value. The contract is in `src/transformers/pipelines/base.py`, in the abstract methods `_sanitize_parameters`, `preprocess`, `_forward` and `postprocess` of `Pipeline`. The factory is `pipeline()` in `src/transformers/pipelines/__init__.py`. It reads the task table `SUPPORTED_TASKS` and builds a class such as `TextGenerationPipeline` or `AutomaticSpeechRecognitionPipeline`.

**The CLI** is a Typer app in `src/transformers/cli/transformers.py`. It gives terminal users the same powers as Python users: `transformers chat` talks to a served model, `transformers serve` starts an OpenAI-compatible HTTP server, `transformers download` warms the cache, and `transformers env` prints diagnostic versions.

**Distributed** adds native parallelism to `PreTrainedModel` through `DistributedMixin` in `src/transformers/distributed/mixin.py`. A `DistributedConfig` says how many devices go to tensor parallel (TP), pipeline parallel (PP), expert parallel (EP) and fully sharded data parallel (FSDP2). The code then shards parameters as PyTorch `DTensor`s, installs communication around layers, or wraps modules with `torch.distributed.fsdp.fully_shard`.

**Exporters** take a live `PreTrainedModel` and one set of sample inputs, trace the graph, and save a portable program. `HfExporter` in `src/transformers/exporters/base.py` is the abstract base. The four built-in backends are Dynamo (`torch.export`), ONNX, ExecuTorch and OpenVINO.

**Decision** is a small subsystem for models that pick an answer instead of writing one. `DecisionConfig` in `src/transformers/decision/configuration_utils.py` holds the labels, temperatures and chat template. `DecisionMixin.decide` in `src/transformers/decision/modeling_utils.py` runs one forward pass and scores the options.

**The remaining helpers** are the data collators (`src/transformers/data/data_collator.py`), the model card writer (`src/transformers/modelcard.py`), two debug tools (`debug_utils.py`, `model_debugging_utils.py`) and the time-series distribution heads (`time_series_utils.py`).

## File map

| path | what it does |
| - | - |
| `pipelines/base.py` | `Pipeline`, `ChunkPipeline`, `PipelineRegistry`, `PipelineDataFormat`, `pad_collate_fn`, `load_model`. The contract and the batching core. |
| `pipelines/__init__.py` | `pipeline()` factory, `SUPPORTED_TASKS`, `TASK_ALIASES`, `REMOVED_TASKS`, lazy class lookup. |
| `pipelines/pt_utils.py` | `PipelineDataset`, `PipelineIterator`, `PipelineChunkIterator`, `PipelinePackIterator`, `KeyDataset`, `KeyPairDataset`. |
| `pipelines/text_generation.py` | `TextGenerationPipeline`, the `generate` pipeline for causal LMs and chats. |
| `pipelines/image_text_to_text.py` | `ImageTextToTextPipeline`, the vision-language chat pipeline. |
| `pipelines/automatic_speech_recognition.py` | `AutomaticSpeechRecognitionPipeline`, a `ChunkPipeline` for CTC, seq2seq, Whisper, TDT and Cohere ASR v2. |
| `pipelines/zero_shot_classification.py` | `ZeroShotClassificationPipeline` and its argument handler, NLI-based classification. |
| `pipelines/any_to_any.py` | `AnyToAnyPipeline`, the generic multimodal generation pipeline. |
| `pipelines/decision.py` | `DecisionPipeline`, the pipeline around `DecisionConfig` and `decide`. |
| `pipelines/audio_utils.py` | `ffmpeg_read`, byte chunking and microphone streaming helpers. |
| `pipelines/*.py` | The other task pipelines: classification, detection, segmentation, depth, masks, audio, video, fill-mask, keypoint matching. |
| `cli/transformers.py` | The Typer app: registers `add-new-model-like`, `chat`, `download`, `env`, `serve`, `version`. |
| `cli/chat.py` | `Chat`, the terminal chat client that talks to a `serve` endpoint. |
| `cli/serve.py` | `Serve`, the command that starts the HTTP server or several API server processes. |
| `cli/download.py` | `download`, which calls `AutoModel` and `AutoTokenizer` for one model id. |
| `cli/system.py` | `env` and `version`, the diagnostic commands. |
| `cli/add_new_model_like.py` | Interactive scaffolding that copies an existing model into a new model name. |
| `cli/serving/server.py` | `build_server`, the FastAPI app factory and its routes. |
| `cli/serving/model_manager.py` | `ModelLoader`, `ModelManager`, `EngineClient`: models in their own process, with idle timeouts. |
| `cli/serving/chat_completion.py`, `completion.py`, `response.py`, `systemone.py`, `transcription.py` | Handlers for `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/systemone` (decision) and `/v1/audio/transcriptions`. |
| `cli/serving/utils.py` | `GenerationState`, `BaseHandler`, middlewares, streaming and detokenizing helpers. |
| `distributed/configuration_utils.py` | `DistributedConfig`: the sizes and plans of every parallel mode. |
| `distributed/mixin.py` | `DistributedMixin`: plan merging, apply order, save/load hooks on `PreTrainedModel`. |
| `distributed/utils.py` | `TransformersDeviceMesh`, `initialize_distributed_mesh`, `gather_full_state_dict`, process-group helpers. |
| `distributed/tensor_parallel.py` | The TP style classes (`ColwiseParallel`, `RowwiseParallel`, ...) and `apply_tensor_parallelism`. |
| `distributed/pipeline_parallel.py` | `PipelineStage`, point-to-point sends, layer ranges, `apply_pipeline_parallelism`. |
| `distributed/expert_parallel.py` | Expert sharding and the token dispatch implementations (`AllToAllEP`, `AllReduceEP`, `MegaMoeEP`). |
| `distributed/fsdp.py` | FSDP2 wrapping with `fully_shard`, plan verification, PEFT hooks. |
| `distributed/checkpoint.py` | Sharded save and load of model and optimizer state. |
| `distributed/sharding_utils.py` | `DtensorShardOperation`: load only the local shard of each checkpoint tensor. |
| `distributed/parallel_utils.py` | `ParallelInterface` registry, `ALL_PARALLEL_STYLES`, plan-name matching. |
| `exporters/base.py` | `HfExporter`, `ExportedModel`, `ExportedComponent`, the `export.json` manifest. |
| `exporters/auto.py` | `EXPORT_BACKENDS`, `register_backend`, `AutoExportConfig`, `AutoHfExporter`. |
| `exporters/configs.py` | `ExportFormat`, `ExportConfigMixin`, `DynamoConfig`, `OnnxConfig`, `ExecutorchConfig`, `OpenVINOConfig`. |
| `exporters/exporter_dynamo.py` | `DynamoExporter`: `torch.export` to `.pt2`. |
| `exporters/exporter_onnx.py` | `OnnxExporter`: convert the Dynamo graph to `onnx_ir.Model`, optional ORT fusions. |
| `exporters/exporter_executorch.py` | `ExecutorchExporter`: lower to an ExecuTorch `.pte` program. |
| `exporters/exporter_openvino.py` | `OpenVINOExporter`: convert to OpenVINO IR `.xml` and `.bin`. |
| `exporters/metadata.py` | `ExportMetadata`: dtype, device, traced kwargs, pytree specs. |
| `exporters/utils.py` | Patches, output patching, generation decomposition, package checks. |
| `exporters/onnxruntime_fusions.py` | Graph rewrites that fuse patterns into ONNX Runtime ops. |
| `exporters/quantizers/` | `ExportQuantizer` base and the NNCF, ONNX Runtime and PT2E quantizers. |
| `exporters/runners/` | `ModelRunner` base and one runner per backend. |
| `decision/configuration_utils.py` | `DecisionConfig`, saved as `decision.json` and `decision_template.jinja`. |
| `decision/modeling_utils.py` | `DecisionMixin`, `decide`, `process_scores`. |
| `decision/template_utils.py` | `Question`, `NoulQuestion`, `ChoiceQuestion`, `ScoreQuestion`, `MARK`, `SPLIT`, `prepare_inputs`. |
| `data/data_collator.py` | All collator classes and functions used by training. |
| `modelcard.py` | `TrainingSummary`, `from_trainer`, `parse_log_history`, `to_model_card`. |
| `debug_utils.py` | `DebugUnderflowOverflow`: find inf and nan in a forward pass. |
| `model_debugging_utils.py` | `model_addition_debugger_context`: record every forward call as JSON. |
| `time_series_utils.py` | `DistributionOutput` heads: Student-T, Normal, Negative Binomial. |

## How it works, step by step

### 1. The Pipeline contract

`Pipeline` in `pipelines/base.py` is abstract. It extends `_ScikitCompat` (so it has `transform` and `predict`, both forwarding to `__call__`) and `PushToHubMixin` (so it can be uploaded). A task pipeline implements four methods:

- `_sanitize_parameters(**pipeline_parameters)` splits arbitrary keyword arguments into three dicts: preprocess, forward and postprocess parameters.
- `preprocess(input_, **params)` returns a dict of model inputs, at least one tensor.
- `_forward(model_inputs, **params)` runs the model. It must not care about the device.
- `postprocess(model_outputs, **params)` turns tensors into user-friendly values.

The base class wraps `_forward` in `forward()`. That method enters `device_placement()` (a context that selects the CUDA, MLU, MUSA or XPU device), enters the inference context (`torch.no_grad` by default), moves every input tensor to `self.device`, calls `_forward`, then moves the outputs back to CPU.

`run_single` is the smallest path:

```python
model_inputs = self.preprocess(inputs, **preprocess_params)
model_outputs = self.forward(model_inputs, **forward_params)
outputs = self.postprocess(model_outputs, **postprocess_params)
```

`ChunkPipeline` overrides `run_single`. Its `preprocess` is a generator: one input becomes many chunks. The pipeline forwards each chunk and gives the list of all outputs to `postprocess`. This is how ASR handles a long audio file and how zero-shot classification handles one NLI pair per label.

### 2. Construction, device selection and generation kwargs

`Pipeline.__init__` takes `model`, `tokenizer`, `feature_extractor`, `image_processor`, `video_processor`, `processor`, `task`, `device` and `binary_output`. It first pops `args_parser`, `torch_dtype` and `dtype` so they do not reach `_sanitize_parameters`.

Device selection is a chain:

1. A model loaded by Accelerate (`hf_device_map`) cannot also take `device`; that raises `ValueError`.
2. `device=None` uses the first mapped device, else `0`. `-1` keeps the model's existing device.
3. A `torch.device` or a string such as `"cuda:1"` is checked for XPU or HPU availability, then used.
4. A negative integer means CPU. A non-negative one is tried as MLU, MUSA, CUDA, NPU, HPU, XPU, MPS, then CPU.
5. If `torch.distributed` is already initialized (`_is_torch_distributed_initialized`), the model's own device wins.

Then `model.to(self.device)` runs, unless the model is already there or was loaded with Accelerate.

If the pipeline class sets `_pipeline_calls_generate` and the model `can_generate()`, the constructor also:

- loads an optional assistant model for speculative decoding through `load_assistant_model`;
- collects `_generate_kwargs` from the keys that `GenerationConfig()` defines, minus the pipeline's `_non_generation_params`;
- builds `_generation_defaults` from `_default_generation_config.to_diff_dict()`, and sets `pad_token_id` from the tokenizer.

Finally, `batch_size` and `num_workers` are popped from `kwargs`, and `_sanitize_parameters(**kwargs)` fills the three stored parameter dicts.

The `_load_tokenizer`, `_load_processor`, `_load_image_processor`, `_load_video_processor` and `_load_feature_extractor` class flags say what the factory must load. `True` means required, `None` means optional and `False` means never. For example, `TextGenerationPipeline` sets `_load_tokenizer = True` and all others `False`, while `ImageTextToTextPipeline` sets only `_load_processor = True`.

### 3. Calling a pipeline

`Pipeline.__call__(inputs, *args, num_workers=None, batch_size=None, **kwargs)` is the dispatch point.

- Positional `args` are ignored with a warning.
- Chat inputs are detected and wrapped in `Chat`. For a generator, the code peeks at the first item with `next`, then puts it back with `_reform_generator`. For a list or `KeyDataset`, it checks `inputs[0]` with `is_valid_message`.
- `num_workers` defaults to the stored value or `0`. `batch_size` defaults to the stored value or `1`.
- `_sanitize_parameters(**kwargs)` runs again for this call, and its results are merged over the stored ones.
- `call_count` grows. After 10 calls on CUDA, the pipeline warns once that a dataset input is more efficient.
- A `list` input is consumed eagerly: `list(final_iterator)`.
- A `Dataset` or a generator returns the iterator itself, so nothing is materialized.
- A `ChunkPipeline` with one item returns the next item of an iterator over `[inputs]`.
- Anything else goes to `run_single`.

### 4. Batching and the iterator stack

`get_iterator` is the batching engine. It builds a chain of `torch.utils.data.DataLoader` and the classes in `pipelines/pt_utils.py`.

1. If the input is `Sized`, wrap it in `PipelineDataset`, which applies `preprocess` in `__getitem__`. Else wrap it in `PipelineIterator`. For iterable inputs, `num_workers` is forced to 1.
2. Set `TOKENIZERS_PARALLELISM=false` if it is unset.
3. Pick the collate function: `no_collate_fn` for `batch_size == 1`, else `pad_collate_fn(self.tokenizer, feature_extractor or image_processor)`.
4. Build `DataLoader(dataset, num_workers, batch_size, collate_fn)`.
5. Wrap it in `PipelineIterator(dataloader, self.forward, forward_params, loader_batch_size=batch_size)`. This unrolls each batch back into single items.
6. Wrap again in `PipelineIterator(model_iterator, self.postprocess, postprocess_params)`.

```mermaid
sequenceDiagram
    participant IN as "input list or dataset"
    participant DS as "PipelineDataset: preprocess"
    participant DL as "DataLoader: collate and batch"
    participant FW as "PipelineIterator: forward"
    participant PP as "PipelineIterator: postprocess"
    IN->>DS: "one raw item"
    DS->>DL: "model inputs"
    DL->>FW: "padded batch"
    FW->>PP: "one output per item"
    PP-->>IN: "friendly result"
```

`pad_collate_fn` pads a batch. It needs at least a tokenizer or a feature extractor. A tokenizer without `pad_token_id` is an error. `_pad` handles each key:

- 1-D tensors are concatenated, not padded.
- `pixel_values` of dimension 5 and `pixel_attention_mask` are padded on the patch axis.
- `pixel_values` and `image` are concatenated on the batch axis.
- 4-D `input_features` (mel spectrograms) are concatenated.
- Other tensors are padded to the longest sequence with the key's padding value (attention masks 0, `p_mask` 1, unknown keys 0), on the tokenizer's or feature extractor's side.

`ChunkPipeline.get_iterator` is different. It uses `PipelineChunkIterator` over the preprocess generator, a DataLoader, `PipelinePackIterator` over `forward` (which regroups chunks using the `is_last` flag), then `PipelineIterator` over `postprocess`.

### 5. The pipeline factory and the task registry

`SUPPORTED_TASKS` in `pipelines/__init__.py` is a dict from task name to a small dict:

| field | meaning |
| - | - |
| `impl` | Dotted path to the pipeline class, resolved lazily by `_resolve_impl`. |
| `pt` | Tuple of `AutoModelFor...` classes to try, in order. |
| `default` | `{"model": (repo_id, revision)}`, the model used when the user gives none. |
| `type` | Modality: `text`, `audio`, `image`, `video` or `multimodal`. |

At this commit there are 25 tasks, from `audio-classification` to `any-to-any`. `TASK_ALIASES` maps `sentiment-analysis` to `text-classification`, `ner` to `token-classification` and `text-to-speech` to `text-to-audio`. `REMOVED_TASKS` explains replacements for `summarization`, `translation`, `question-answering`, `visual-question-answering`, `vqa`, `image-to-image` and `text2text-generation`. `_resolve_deprecated_task` redirects `image-to-text` to `image-text-to-text` with a warning, and raises `KeyError` for removed tasks.

The factory `pipeline()` does this:

1. Require at least a `task` or a `model`. A tokenizer or feature extractor without a model is an error.
2. Build `hub_kwargs` (`revision`, `token`, `trust_remote_code`, `local_files_only`, `code_revision`) and resolve the revision once with `resolve_revision`.
3. Load the config with `AutoConfig.from_pretrained`. If the model is a PEFT adapter, `find_adapter_config_file` finds it and the base model is loaded instead.
4. Read `config.custom_pipelines`. If there is exactly one and no task was given, use it.
5. If the task is still `None`, ask the Hub with `get_task(model)`, which reads `pipeline_tag`. Offline mode makes this an error.
6. Normalize with `check_task(task)` through `PIPELINE_REGISTRY`, then resolve the class from `targeted_task["impl"]`.
7. If no model was given, take the task default with `get_default_model_and_revision` and warn.
8. Handle `device_map` (conflicts with `device` and with `model_kwargs["device_map"]`) and `dtype` (with the deprecated `torch_dtype` path).
9. Load the model with `load_model`, which tries every class in `targeted_task["pt"]` plus any class named in `config.architectures`. It catches `OSError`, `ValueError`, `TypeError` and `RuntimeError`, retries once in `float32` if a `dtype` was requested, and raises with every traceback if all fail.
10. Resolve each component only if the pipeline's `_load_*` flag allows it: `_resolve_tokenizer`, `_resolve_image_processor`, `_resolve_feature_extractor`, `_resolve_processor`, `_resolve_video_processor`. Each accepts an object, a string, or a `(string, kwargs)` tuple.
11. Instantiate `pipeline_class(model=model, task=task, **kwargs)`.

`PipelineRegistry.check_task` normalizes aliases. `PipelineRegistry.register_pipeline` adds a task at runtime and records it on the class as `_registered_impl`, which `save_pretrained` can then write into `config.custom_pipelines`.

### 6. Four pipelines in detail

**`TextGenerationPipeline`** (`text_generation.py`). It sets `_pipeline_calls_generate = True` and a default config of `max_new_tokens=256`, `do_sample=True`, `temperature=0.7`. The constructor checks the model against `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES` and switches the tokenizer to left padding.

`_sanitize_parameters` splits the arguments: tokenizer options go to preprocess, the rest go to `generate`, and `return_full_text`, `return_tensors` and `return_text` become a `ReturnType` (`TENSORS`, `NEW_TEXT`, `FULL_TEXT`) for postprocess. `stop_sequence` becomes `stop_strings`.

`preprocess` tokenizes `prefix + prompt`, or applies the chat template to a `Chat` with `add_generation_prompt` and `continue_final_message`. `_forward` calls `self.model.generate` and reshapes the output to `(input batch, sequences per input, ...)`. `postprocess` decodes the tokens after the prompt, and for `FULL_TEXT` re-attaches the prompt or appends the assistant message to the chat.

**`ImageTextToTextPipeline`** (`image_text_to_text.py`). It loads only a processor. `__call__` accepts images, text, chats, or a dict `{"images": ..., "text": ...}`. `preprocess` loads images with `load_images`, calls `self.processor(images=..., text=..., return_tensors="pt")` and casts to the model dtype. Chat inputs are rendered with `processor.apply_chat_template`. With chats and `batch_size > 1`, the custom `get_iterator` groups inputs by continuation mode and forwards each group through `_forward_batches`. `_forward` calls `model.generate`, and `postprocess` uses `processor.post_process_image_text_to_text`, removes the decoded prompt from the start of the answer, and returns `{"input_text", "generated_text"}` records.

**`AutomaticSpeechRecognitionPipeline`** (`automatic_speech_recognition.py`) is a `ChunkPipeline`. It loads a feature extractor and a tokenizer, and its default generation config is `max_new_tokens=256`, `num_beams=5`. The constructor picks a decoding type from the model: `seq2seq_whisper`, `seq2seq_cohere_asr_v2`, `seq2seq`, `tdt`, `ctc_with_lm` or `ctc`.

`preprocess` accepts a URL or local path, raw bytes, a numpy array, a torch tensor, a torchcodec `AudioDecoder`, or a dict with `raw`/`array`, `sampling_rate` and optional `stride`. Bytes go through `ffmpeg_read`. Audio is downmixed by `_to_mono`, resampled with torchaudio when the rates differ, and cut by `chunk_iter` when `chunk_length_s` is set. The stride is rescaled to model frames by `rescale_stride`, using `_align_to` (`config.inputs_to_logits_ratio`).

`_forward` dispatches by type. Seq2seq, Whisper and Cohere call `model.generate`; CTC runs the model and takes `logits.argmax(-1)`; TDT calls `generate`. `postprocess` cuts each chunk by its stride, concatenates, and decodes. CTC uses `tokenizer.decode`; Whisper uses `tokenizer._decode_asr` with a time precision; CTC with a language model uses `pyctcdecode`'s `decode_beams`. For overlapping seq2seq chunks, `_find_longest_common_sequence` joins the outputs by matching the longest suffix-prefix overlap.

**`ZeroShotClassificationPipeline`** (`zero_shot_classification.py`) is a `ChunkPipeline` too. `ZeroShotClassificationArgumentHandler` turns each candidate label into an NLI pair `[sequence, hypothesis_template.format(label)]`. `preprocess` yields one chunk per label with `is_last` on the last one. `_parse_and_tokenize` uses `TruncationStrategy.ONLY_FIRST`, so the hypothesis is never cut. `entailment_id` searches `label2id` for a label starting with `"entail"`. `postprocess` reshapes the logits to `(sequences, labels, classes)`. With `multi_label`, it softmaxes over the contradiction and entailment logits for each label. Otherwise it softmaxes the entailment logits over all labels. It returns `{"sequence", "labels", "scores"}`.

### 7. The CLI

`cli/transformers.py` builds one Typer app with `typer_factory` from `huggingface_hub`, registers the commands, and `main()` calls `check_cli_update("transformers")` before `app()`.

- `transformers env` and `transformers version` come from `cli/system.py`. `env` prints versions of transformers, Python, the Hub client, safetensors, Accelerate, DeepSpeed and PyTorch, plus the detected accelerator (SUPA, CUDA, XPU, NPU, HPU or MPS), ready to paste into a GitHub issue. `version` prints `transformers.__version__`.
- `transformers download MODEL_ID` calls `AutoModel.from_pretrained` and `AutoTokenizer.from_pretrained` with `cache_dir`, `force_download` and `trust_remote_code`.
- `transformers add-new-model-like` is an interactive scaffolding tool. `get_user_input` asks for an existing model, a new lowercase name, a paper name and the files to add. `_add_new_model_like_internal` then copies and renames the code, docs and tests.
- `transformers chat` is the `Chat` class in `cli/chat.py`. It is a client, not an engine. It connects to a running `serve` at `http://localhost:8000` by default, checks `/health`, and uses `AsyncInferenceClient` to stream responses. It keeps a chat history and a `GenerationConfig`. Commands are `!help`, `!clear`, `!status`, `!set key=value`, `!example NAME`, `!save` and `!exit`.
- `transformers serve` is the `Serve` class in `cli/serve.py`.

### 8. Serving

`Serve.__init__` declares the CLI options and builds three objects:

- `GenerationState` (in `cli/serving/utils.py`): whether to use continuous batching, `torch.compile`, the batching config, the seed and the maximum request length.
- `ModelLoader`: how a model is loaded (device, dtype, attention implementation, quantization, trust remote code).
- The chat template kwargs, parsed from JSON, with `enable_thinking` set by `--reasoning`.

`Serve.run` then creates a `ModelManager`, one handler per endpoint, and calls `build_server`. Uvicorn serves the app. `run_api_servers(count)` starts one model process with `EngineClient.start_process` and `count` API server processes with `multiprocessing` spawn, all sharing one requests queue and each with its own results queue.

`build_server` in `serving/server.py` adds middlewares (`ApiKeyMiddleware` when `--api-key` is set, CORS, `RequestIdMiddleware`, `CancelOnDisconnect`) and these routes:

| route | handler |
| - | - |
| `POST /v1/chat/completions` | `ChatCompletionHandler` |
| `POST /v1/completions` | `CompletionHandler` |
| `POST /v1/responses` | `ResponseHandler` |
| `POST /v1/systemone` | `SystemOneHandler` |
| `POST /v1/audio/transcriptions` | `TranscriptionHandler` |
| `POST /load_model` | streaming model load |
| `POST /reset` | `ModelManager.shutdown` |
| `GET /v1/models` | list of served models |
| `GET /health` | `ok`, or `503` when the engine died |

```mermaid
flowchart LR
    CLI["transformers serve"] --> MM["ModelManager"]
    MM --> EC["EngineClient"]
    EC --> MP["model process: pipeline and generate"]
    CLI --> API["API server processes"]
    API --> Q["requests queue"]
    Q --> MP
    MP --> RQ["results queue"]
    RQ --> API
```

`ModelManager` and `EngineClient` in `serving/model_manager.py` keep each model in its own process. The client holds the config and processor in the API process, sends requests through a queue, and stops an idle model after `--model-timeout` seconds (default 300, ignored when a model is forced on the command line).

### 9. Distributed: one config, two meshes, four parallel styles

`DistributedConfig` (`distributed/configuration_utils.py`) is a dataclass with these fields:

| field | meaning |
| - | - |
| `tp_size`, `tp_plan` | Tensor-parallel device count and sharding plan (`"auto"` or a dict). |
| `enable_sequence_parallel` | Reserved, not wired yet. |
| `enable_expert_parallel` | Deprecated alias for `ep_size > 1`. |
| `fsdp_size`, `dp_replicate_size` | FSDP shard count and HSDP replica count. |
| `fsdp_plan`, `fsdp_cpu_offload`, `fsdp_mixed_precision` | FSDP2 plan and options. |
| `pp_size` | Pipeline-parallel stages. |
| `ep_size`, `ep_plan`, `ep_implementation` | Expert-parallel size, plan and token dispatch method. |

Two properties matter. `dp_size = dp_replicate_size * fsdp_size`. `efsdp_size = fsdp_size * tp_size // ep_size`, the number of ranks that hold the same experts and FSDP-shard them. `__post_init__` resolves defaults, derives `tp_size` from `WORLD_SIZE` when a plan is given, and validates that `ep_size` is a multiple of `tp_size` and divides `fsdp_size * tp_size`. It rejects FSDP combined with PP at this commit.

`initialize_distributed_mesh` (`distributed/utils.py`) builds two `DeviceMesh`s: a dense one with axes `("pp", "dp_replicate", "fsdp", "tp")` and an expert one with axes `("pp", "dp_replicate", "efsdp", "ep")`. The product of the dense shape must equal the world size. `TransformersDeviceMesh` wraps both.

`DistributedMixin` (`distributed/mixin.py`) is mixed into `PreTrainedModel`. Each model class can declare class-level plans: `_tp_plan`, `_ep_plan`, `_pp_plan`, `_fsdp_plan`. `init_parallel_plans` copies them and merges what the config (`base_model_tp_plan`, ...) and child modules declare. `prepare_distribute_model` returns early when every size is 1, rejects TP together with `device_map`, requires torch 2.8 for FSDP2, and initializes the mesh.

The apply order is visible in the mixin's imports and methods: tensor parallelism (`apply_tensor_parallelism`), pipeline parallelism (`apply_pipeline_parallelism`), expert parallelism (`apply_expert_parallelism`) and FSDP (`apply_fully_sharded_data_parallelism`), with checkpoint save and load around them.

- **Tensor parallel** (`tensor_parallel.py`). `TensorParallelLayer` is the base style. A style can shard one parameter (`shard_param`), rewrite inputs before the forward (`transform_inputs_pre_forward`), wrap the forward (`context_around_forward`), and rewrite outputs (`transform_output_post_forward`). The concrete styles include `ColwiseParallel`, `RowwiseParallel`, `EmbeddingParallel`, `SequenceParallel`, `MoeExpertsParallel`, `LocalParamsParallel` and the `UnitColwiseParallel` and `UnitRowwiseParallel` variants. Sharding produces `DTensor`s placed on the TP mesh. `verify_tp_plan` warns about unused rules and unsharded layers.
- **Pipeline parallel** (`pipeline_parallel.py`). `PipelineStage` is built from a 1-D PP mesh. `layer_range_for_rank` divides the layers over the stages. `communicate("send_forward" / "recv_forward")` moves hidden states between neighbours with `dist.batch_isend_irecv`. `broadcast_from_last` sends the logits from the last stage to every rank, so `generate()` works unchanged.
- **Expert parallel** (`expert_parallel.py`). `MoEParamShard` shards the expert dimension of an MoE module across the EP mesh and updates `module.num_experts` to the local count. `EPImplementation` is the dispatch policy: `AllToAllEP` exchanges routed tokens with all-to-all, `AllReduceEP` runs every rank's experts on a shared batch, `MegaMoeEP` uses DeepGEMM's kernel, and `AutoEP` picks one.
- **FSDP2** (`fsdp.py`). `apply_fully_sharded_data_parallelism` calls `torch.distributed.fsdp.fully_shard` for each module named in the plan. `keep_full_weight` entries set `reshard_after_forward=False`, and the final norm plus LM head are grouped into one wrap when possible. Dispatched experts are sharded on `efsdp` with an explicit gradient divide factor.

Checkpointing lives in `distributed/checkpoint.py`: `_save_model_checkpoint_distributed`, `_load_model_checkpoint_distributed`, `consolidate_distributed_checkpoint`, `save_optimizer_distributed` and `load_optimizer_distributed`. `gather_full_state_dict` in `utils.py` gathers shards to full CPU tensors on rank 0. `DtensorShardOperation` in `sharding_utils.py` loads only a rank's own shard of a checkpoint tensor.

### 10. Exporters

An exporter traces a model once and produces a program that runs without Python model code. `HfExporter` (`exporters/base.py`) defines three abstract hooks: `export_program`, `save_program`, `load_program`. On top of them it offers:

- `export(model, sample_inputs, config)` returns an `ExportedModel` with one component named `"model"`.
- `export_for_generation(...)` decomposes a generative model with `decompose_for_generation` (in `exporters/utils.py`) and exports one component per stage, such as `image_encoder`, `language_model`, `lm_head` and `decode`.

`ExportedModel` holds `components` (name to `ExportedComponent`), `export_format`, `config` and `generation_config`. `save_pretrained` writes one program file per component plus `export.json`, the model config and the generation config. `from_pretrained` reads the manifest, downloads only the named files, and loads each program through its backend. Calling the object runs the runner.

`EXPORT_BACKENDS` in `exporters/auto.py` maps a format to a config class, an exporter class and a runner class. All are stored as dotted paths and imported on first use.

| format | exporter | program | runner |
| - | - | - | - |
| `dynamo` | `DynamoExporter` | `.pt2` `ExportedProgram` from `torch.export.export` | `DynamoModelRunner` |
| `onnx` | `OnnxExporter` (extends Dynamo) | `.onnx` `onnx_ir.Model` from `torch.onnx.export` | `OnnxModelRunner` |
| `executorch` | `ExecutorchExporter` (extends Dynamo) | `.pte` from `to_edge_transform_and_lower` and `to_executorch` | `ExecutorchModelRunner` |
| `openvino` | `OpenVINOExporter` (extends Dynamo) | OpenVINO IR `.xml` and `.bin` | `OpenVINOModelRunner` |

`register_backend(exporter, runner)` adds a format at runtime. `AutoExportConfig.from_dict` dispatches to the right config class, and `AutoHfExporter.from_config` to the right exporter.

The config classes in `configs.py` carry the options:

| config | main fields |
| - | - |
| `ExportConfigMixin` | `export_format`; `to_dict`, `from_dict`, `to_json_string`. |
| `DynamoConfig` | `dynamic`, `strict`, `dynamic_shapes`, `prefer_deferred_runtime_asserts_over_guards`, `quantizer`. |
| `OnnxConfig` | all of the above plus `opset_version`, `optimize`, `ort_fusions` (cpu, cuda, webgpu, dml). |
| `ExecutorchConfig` | all Dynamo fields plus `backend` (`xnnpack`, `cuda`, `mlx`), `alloc_graph_input`, `alloc_graph_output`, `alloc_mutable_buffers`. |
| `OpenVINOConfig` | all Dynamo fields plus `compress_to_fp16`, `stateful`. |

`ExportMetadata` (`metadata.py`) records what the graph expects: `architecture`, package `versions`, `export_config`, `export_dtype`, `export_device`, traced `kwargs` (rank, shape, dtype per input), scalar constants, and the pytree `in_spec` and `out_spec`. The runner uses the specs to rebuild the original output structure from flat tensors.

Quantization is optional and separate from the model-level quantization of §13. `ExportQuantizer` (`quantizers/base.py`) declares `quantizes_fx_graph`, `supported_formats` and an optional calibration dataset. `PT2EQuantizer` and `NNCFTorchFXQuantizer` quantize the FX graph before conversion. `OnnxRuntimeQuantizer`, `NNCFOnnxQuantizer` and `NNCFOpenVINOQuantizer` quantize the converted model. `ModelRunner` (`runners/base.py`) is the runtime side: `from_program`, `__call__`, `device`, `dtype` and `unflatten`.

### 11. Decision: score an answer instead of generating one

A decision model answers a typed question about a piece of state. The request is `{"state": ..., "questions": {name: question}}`. Each question has a type:

- `noul`: true or false.
- `choice`: one of several named options.
- `score`: one of a list of ordered levels.

`DecisionConfig` stores `labels` per question type, `temperature` per type, a Jinja `chat_template`, `noul_options` (the order of true and false), `sanitize_control_tokens` and an optional LoRA `adapter` subfolder. It is saved as `decision.json` plus `decision_template.jinja`, and loaded by `from_pretrained`.

`template_utils.py` defines `Question` and the strict dataclasses `NoulQuestion`, `ChoiceQuestion` and `ScoreQuestion`. It also defines two sentinel strings: `MARK = "<|mark|>"` and `SPLIT = "<|split|>"`. The template writes marks into the prompt. Which position the head reads depends on the head family, as the module docstring explains: some read the token before each mark, some read the token after each mark, some pool the span between two marks. `prepare_inputs` renders the template, validates and escapes the request, loads images, tokenizes, and returns a list of `(inputs, questions)` pairs. Both sentinels are removed from the input ids, but the positions are kept as `marks`.

`DecisionMixin.decide` (`decision/modeling_utils.py`) is the equivalent of `generate` for these models. It builds `marks`, `num_options` and `question_type_ids`, runs one forward pass, and splits the logits per question. `process_scores` applies the per-type temperature logits processor to each option score.

The difference from generation is the loop. `generate` is autoregressive: it samples a token, appends it, and runs again (§09, §10). A decision is one forward pass. The answer already exists in the logits at fixed positions, so there is no cache, no stopping criteria and no decoder. `DecisionPipeline` (`pipelines/decision.py`) uses `DecisionMixin.decide` when the model is a decision model. Any other chat model can still answer: the pipeline takes the next-token logits of the option labels, using `logits_to_keep=marks - 1`, so only the marked positions are computed.

### 12. Data collators

`data/data_collator.py` holds the glue between a dataset of examples and a training batch.

| class | what it pads or builds |
| - | - |
| `DataCollatorMixin` | Dispatches to `torch_call` or `numpy_call` from `return_tensors`. |
| `DefaultDataCollator` | Stacks tensors and arrays as they are. `label` becomes `labels`. |
| `DataCollatorWithPadding` | Pads inputs with the tokenizer's strategy and moves `label`/`label_ids` to `labels`. |
| `DataCollatorForTokenClassification` | Pads inputs and labels, using `label_pad_token_id=-100`. |
| `DataCollatorForMultipleChoice` | Flattens the choices, pads them together, then reshapes back. |
| `DataCollatorForSeq2Seq` | Pads inputs and target labels separately, and can pre-build `decoder_input_ids` from labels. |
| `DataCollatorForLanguageModeling` | Masked LM (with `mlm_probability`, whole-word masking, 80/10/10 replacement) or causal LM (labels equal inputs). |
| `DataCollatorForPermutationLanguageModeling` | Builds the permutation inputs for XLNet-style training. |
| `DataCollatorWithFlattening` | No padding: concatenates the batch into one long sequence, with separate position ids and optional FlashAttention cumulative lengths. |

### 13. Model cards, debugging and time-series distributions

`modelcard.py` at this commit has no `ModelCard` class. Its main type is the `TrainingSummary` dataclass. `TrainingSummary.from_trainer(trainer, ...)` fills it from a `Trainer`: the dataset tag from the trainer dataset's `builder_name`, the base model from `config._name_or_path`, and the task from `TASK_MAPPING` (model class to task name). `parse_log_history` extracts training loss, eval lines and final metrics. `extract_hyperparameters_from_trainer` records learning rate, batch sizes, optimizer, scheduler and epochs. `to_model_card` writes YAML metadata (including a `model-index` with results) followed by Markdown sections.

`debug_utils.DebugUnderflowOverflow` attaches forward hooks to every module. It records the absolute minimum and maximum of each weight, input and output. When an inf or nan appears, it raises and prints the last `max_frames_to_save` frames (21 by default), so you can see which layer first exploded. It has two modes: detect (the default) and trace specific batch numbers (`trace_batch_nums`), with optional early stop (`abort_after_batch_num`).

`model_debugging_utils.model_addition_debugger_context(model, debug_path=...)` is for people adding a new model. Inside the context, every module's `forward` is wrapped. The wrappers build a call tree, serialize each call's inputs and outputs (as `repr` strings, or as safetensors files when `use_repr=False`), prune the intermediate layers, and write a nested JSON trace. The original forwards are restored in the `finally` block.

`time_series_utils.py` provides the distribution heads used by time-series models. `DistributionOutput` maps a hidden vector to distribution parameters through `ParameterProjection` (linear layers) and `domain_map`, which forces each parameter into its valid domain. `StudentTOutput` gives a Student-T (`df`, `loc`, `scale`), `NormalOutput` a Normal (`loc`, `scale`), and `NegativeBinomialOutput` a Negative Binomial (`total_count`, `logits`) that scales the logits, not the integer counts. `AffineTransformed` adds a location and scale around any base distribution.

## Key data structures

| name | fields | meaning |
| - | - | - |
| `Pipeline` | `model`, `tokenizer`, `feature_extractor`, `image_processor`, `video_processor`, `processor`, `task`, `device`, `binary_output`, `_batch_size`, `_num_workers`, `_preprocess_params`, `_forward_params`, `_postprocess_params`, `call_count` | The shared pipeline state. |
| `SUPPORTED_TASKS[task]` | `impl`, `pt`, `default`, `type` | What the factory needs for one task. |
| `ExportedModel` | `components`, `export_format`, `config`, `generation_config`, `_runners` | A saved export, callable through its runner. |
| `ExportMetadata` | `architecture`, `packages`, `export_config`, `export_dtype`, `export_device`, `kwargs`, `in_spec`, `out_spec`, `in_constants`, `out_constants` | The JSON record written next to each program. |
| `DistributedConfig` | `tp_size`, `tp_plan`, `fsdp_size`, `dp_replicate_size`, `fsdp_plan`, `pp_size`, `ep_size`, `ep_plan`, `ep_implementation`, ... | Sizes and plans of all parallel modes. |
| `TransformersDeviceMesh` | dense mesh, expert mesh | The two `DeviceMesh`s the plans index. |
| `DecisionConfig` | `labels`, `temperature`, `chat_template`, `noul_options`, `sanitize_control_tokens`, `adapter` | Settings of a decision model. |
| `Question` | `name`, `type`, `instructions`, `options`, `labels`, `descriptions` | One normalized question. |
| `TrainingSummary` | `model_name`, `language`, `license`, `tags`, `finetuned_from`, `tasks`, `dataset`, `eval_results`, `hyperparameters`, ... | Everything a generated model card needs. |

## Pseudocode

Simplified `Pipeline.__call__`, from `pipelines/base.py`:

```python
# Simplified: the real code also handles chats, KeyDataset and ChunkPipeline details.
def __call__(self, inputs, num_workers=None, batch_size=None, **kwargs):
    num_workers = num_workers if num_workers is not None else (self._num_workers or 0)
    batch_size = batch_size if batch_size is not None else (self._batch_size or 1)

    pre, fwd, post = self._sanitize_parameters(**kwargs)
    pre = {**self._preprocess_params, **pre}
    fwd = {**self._forward_params, **fwd}
    post = {**self._postprocess_params, **post}

    if isinstance(inputs, list):
        return list(self.get_iterator(inputs, num_workers, batch_size, pre, fwd, post))
    if isinstance(inputs, Dataset) or isinstance(inputs, GeneratorType):
        return self.get_iterator(inputs, num_workers, batch_size, pre, fwd, post)
    if isinstance(self, ChunkPipeline):
        return next(iter(self.get_iterator([inputs], num_workers, batch_size, pre, fwd, post)))
    return self.run_single(inputs, pre, fwd, post)
```

Simplified `pipeline()` factory, from `pipelines/__init__.py`:

```python
# Simplified: revision resolution, adapters and device_map handling are left out.
def pipeline(task=None, model=None, config=None, tokenizer=None, device=None, **kwargs):
    if task is None and model is None:
        raise RuntimeError("Provide a task or a model")

    if isinstance(config, str):
        config = AutoConfig.from_pretrained(config)
    elif config is None and isinstance(model, str):
        config = AutoConfig.from_pretrained(model)

    if task is None:
        task = get_task(model)          # reads pipeline_tag from the Hub

    task, targeted_task, task_options = check_task(task)
    if model is None:
        model, revision = get_default_model_and_revision(targeted_task, task_options)

    model = load_model(model, config=config, model_classes=targeted_task["pt"], task=task, **kwargs)

    pipeline_class = _resolve_impl(targeted_task["impl"])
    if pipeline_class._load_tokenizer:
        tokenizer = _resolve_tokenizer(tokenizer, ...)
    # ... same for processor, image, video and feature extractor ...

    return pipeline_class(model=model, task=task, tokenizer=tokenizer, device=device, **kwargs)
```

## Knobs

**Pipelines**

- `pipeline(task=...)`: task or alias. The task list is `SUPPORTED_TASKS` plus `TASK_ALIASES`, read in `check_task`.
- `pipeline(model=...)`: model id or instance. If omitted, `get_default_model_and_revision` picks the task default.
- `device=`: `-1` or `"cpu"` for CPU, an ordinal or `"cuda:1"`, or a `torch.device`. Read in `Pipeline.__init__`.
- `device_map=`: passed to `from_pretrained`. Mutually exclusive with `device` in practice; `pipeline()` warns.
- `dtype=`: `"auto"` by default, or any torch dtype name. `torch_dtype` still works but warns.
- `batch_size=`, `num_workers=`: stored by `Pipeline.__init__` and used by `get_iterator`.
- `revision=`, `token=`, `trust_remote_code=`, `local_files_only=`: Hub options, collected in `hub_kwargs`.
- `TOKENIZERS_PARALLELISM`: set to `false` by `get_iterator` when unset.

**CLI**

- `transformers serve MODEL [--port 8000] [--host localhost] [--api-key K] [--device auto] [--dtype auto] [--continuous-batching] [--compile] [--quantization bnb-4bit|bnb-8bit] [--reasoning on|off|auto] [--chat-template-kwargs JSON] [--decision-config FILE] [--max-model-len N] [--model-timeout S] [--api-server-count N] [--enable-cors]`. Read in `cli/serve.py`.
- Continuous batching tuning: `--cb-block-size`, `--cb-num-blocks`, `--cb-max-batch-tokens`, `--cb-max-memory-percent`, `--cb-use-cuda-graph`.
- `transformers chat MODEL [BASE_URL] [flags] [--system-prompt ...] [--generation-config ...] [--save-folder ...]`. Flags use `key=value`, parsed by `parse_generate_flags`.

**Distributed**

- Model class plans: `_tp_plan`, `_ep_plan`, `_pp_plan`, `_fsdp_plan`, and config fields `base_model_tp_plan`, `base_model_ep_plan`, `base_model_pp_plan`, `base_model_fsdp_plan`.
- Environment: `WORLD_SIZE`, `LOCAL_RANK`, `RANK` are read by `initialize_distributed_mesh` and `DistributedConfig`.

**Exporters**

- `DynamoConfig(dynamic=, strict=, dynamic_shapes=, prefer_deferred_runtime_asserts_over_guards=, quantizer=)`.
- `OnnxConfig(..., opset_version=, optimize=, ort_fusions="cpu"|"cuda"|"webgpu"|"dml")`.
- `ExecutorchConfig(..., backend="xnnpack"|"cuda"|"mlx", alloc_graph_input=, alloc_graph_output=, alloc_mutable_buffers=)`.
- `OpenVINOConfig(..., compress_to_fp16=, stateful=)`.
- `multi_token_decode=` and `generation_config=` on `export_for_generation`.

**Decision**

- `decision_config=` on `pipeline("decision", ...)`: a repo, a path or an object.

**Data collators**

- `DataCollatorForLanguageModeling(tokenizer, mlm=, mlm_probability=, whole_word_mask=, mask_replace_prob=, random_replace_prob=)`.
- `DataCollatorWithFlattening(return_position_ids=, separator_id=, return_flash_attn_kwargs=, return_seq_idx=, position_ids_start=)`.

## How it connects

- **From the tokenizer and processors (§07, §08):** every pipeline calls `tokenizer(...)`, `processor(...)` or `feature_extractor(...)` in `preprocess`. `pad_collate_fn` reads their `pad_token_id`, `padding_side` and `model_input_names`.
- **From the auto classes (§04):** `pipeline()` resolves `AutoConfig`, `AutoTokenizer`, `AutoProcessor`, `AutoImageProcessor`, `AutoFeatureExtractor`, `AutoVideoProcessor` and the `AutoModelFor...` classes.
- **From the model core (§02):** `Pipeline.check_model_type` checks the class name against the auto mapping names. `Pipeline.forward` uses `model.device`, `model.dtype` and `model.can_generate()`.
- **From generation and caches (§09, §10, §11):** text-generation, image-text-to-text and the generative ASR paths call `model.generate`. `Pipeline.__init__` splits `GenerationConfig` keys, and `_prepare_generate_kwargs` merges them with the model's generation config.
- **From the KV cache (§11):** `export_for_generation` traces with a cache; `ExportMetadata.in_spec` and `out_spec` can hold cache pytree specs.
- **To training (§12):** `data/data_collator.py` is what the `Trainer` feeds to models, and `modelcard.TrainingSummary.from_trainer` is what it writes after training.
- **To quantization and hardware (§13):** the export quantizers here are a separate, export-time family. Model-level quantization (`BitsAndBytesConfig`, `--quantization` in `serve`) belongs to §13.
- **From loading (§03):** `load_model` in the pipeline factory uses `from_pretrained`. Distributed loading uses `DtensorShardOperation` inside the checkpoint loader of §03.
- **To §15:** every file in the file map is listed in the source-tree section.

## Not confirmed

- An older description names a `_batch` helper in `pipelines/base.py`. No `_batch` method exists in that file at commit 810061e. Batching is done by `get_iterator` with a torch `DataLoader`.
- An older description lists a `transformers system` subcommand. At this commit, `cli/system.py` registers `env` and `version`. There is no `system` command.
- The ExecuTorch, OpenVINO and ONNX backends were read, not run: their optional packages are not installed here, so their runtime behavior is unconfirmed by execution.
- The exact runtime choices of the continuous-batching engine in `cli/serving/utils.py` (which kernel runs on which device) were only partly read and are not confirmed here.
- `DecisionConfig.logits_processors` caches its result in `_logits_processors`, an attribute that is not a dataclass field. Whether that attribute survives every serialization path was not tested.
